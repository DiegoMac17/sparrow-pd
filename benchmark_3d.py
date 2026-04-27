"""
benchmark_3d.py

3D deep-learning baselines for Parkinson's disease subtype classification.
Models: 3D ResNet-10 and Swin UNETR (with/without SSL pretrained weights).

Usage:
    python benchmark_3d.py --config configs/benchmarks/3d_resnet10_config.json

The script:
  1. Inherits the SPARROW test patient split (from the original 500-sample dataset)
     so comparisons are fair for the overlapping MRI-available patients.
  2. Trains with AMP, early stopping on val BAC, and per-epoch checkpointing.
  3. Writes results to results/baseline/<model_name>/<model_name>_results.json.
"""

import argparse
import io
import json
import os
import zipfile

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset

# MONAI imports
from monai.networks.nets import resnet10, SwinUNETR
from monai.transforms import (
    Compose,
    CropForegroundd,
    RandFlipd,
    RandGaussianNoised,
    RandRotated,
    RandZoomd,
    Resized,
    ScaleIntensityRangePercentilesd,
    ToTensord,
)

import nibabel as nib
import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from collections import Counter

from results import DIAGNOSIS_MAP

# ---------------------------------------------------------------------------
# Label map (derived from results.py DIAGNOSIS_MAP)
# ---------------------------------------------------------------------------

NUM_CLASSES = len(DIAGNOSIS_MAP)
LABEL_NAMES = [DIAGNOSIS_MAP[i] for i in range(NUM_CLASSES)]


# ---------------------------------------------------------------------------
# Split inheritance from SPARROW PatientDataset
# ---------------------------------------------------------------------------

def get_sparrow_test_patnos(json_dir: str, test_size: float, val_size: float,
                             random_state: int) -> set:
    """
    Replicate PatientDataset.set_data_splits() on the full 500-sample JSON dir
    and return the set of patient IDs (PATNOs) that fall in the test split.
    """
    records = []
    for fname in os.listdir(json_dir):
        if not fname.endswith(".json"):
            continue
        stem = os.path.splitext(fname)[0]
        parts = stem.split("_")
        if len(parts) < 3:
            continue
        try:
            label = int(float(parts[2]))
        except ValueError:
            continue
        records.append({"patno": parts[0], "label": label})

    if not records:
        raise RuntimeError(f"No JSON files found in {json_dir}")

    df = pd.DataFrame(records)
    groups = df["patno"].tolist()

    # Patient-level majority label for stratification
    group_to_counts: dict = {}
    for g, lbl in zip(groups, df["label"].tolist()):
        group_to_counts.setdefault(g, Counter())[lbl] += 1

    unique_groups = list(group_to_counts.keys())
    group_labels = [group_to_counts[g].most_common(1)[0][0] for g in unique_groups]

    _, test_groups = train_test_split(
        unique_groups,
        test_size=test_size,
        stratify=group_labels,
        random_state=random_state,
    )
    return set(test_groups)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class MRI3DDataset(Dataset):
    """Streams NIfTI volumes directly from ZIP archives — no extraction needed."""

    def __init__(self, samples: list, transform: Compose):
        """
        Args:
            samples: list of {"zip_path": str, "internal_path": str, "label": int}
            transform: MONAI Compose transform
        """
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        with zipfile.ZipFile(s["zip_path"], "r") as zf:
            raw_bytes = zf.read(s["internal_path"])
        fh = nib.FileHolder(fileobj=io.BytesIO(raw_bytes))
        img_obj = nib.Nifti1Image.from_file_map({"header": fh, "image": fh})
        img = img_obj.get_fdata(dtype=np.float32)[np.newaxis]  # (1,H,W,D)
        data = {"image": img, "label": s["label"]}
        data = self.transform(data)
        return data["image"], data["label"]


def build_transforms(train: bool, spatial_size=(128, 128, 128)):
    keys = ["image"]
    t = [
        ScaleIntensityRangePercentilesd(keys=keys, lower=1, upper=99,
                                        b_min=0.0, b_max=1.0, clip=True),
        CropForegroundd(keys=keys, source_key="image"),
        Resized(keys=keys, spatial_size=spatial_size),
    ]
    if train:
        t += [
            RandFlipd(keys=keys, prob=0.5, spatial_axis=0),
            RandFlipd(keys=keys, prob=0.5, spatial_axis=1),
            RandFlipd(keys=keys, prob=0.5, spatial_axis=2),
            RandRotated(keys=keys, prob=0.3, range_x=0.2, range_y=0.2, range_z=0.2),
            RandZoomd(keys=keys, prob=0.3, min_zoom=0.9, max_zoom=1.1),
            RandGaussianNoised(keys=keys, prob=0.2, std=0.01),
        ]
    t.append(ToTensord(keys=keys))
    return Compose(t)


def build_samples(zip_index_path: str, sparrow_json_dir: str,
                  test_size: float, val_size: float, random_state: int):
    """
    Returns (train_samples, val_samples, test_samples), each a list of
    {"zip_path": str, "internal_path": str, "label": int, "patno": str}.

    Split strategy:
      - Inherit SPARROW test PATNOs from the original 500-sample split.
      - Among MRI-available samples, force matching PATNOs into test.
      - Re-split the remaining samples into train/val.
    """
    with open(zip_index_path) as f:
        zip_index = json.load(f)

    records = []
    for stem, loc in zip_index.items():
        parts = stem.split("_")
        records.append({
            "stem": stem,
            "patno": parts[0],
            "label": int(parts[2]),
            "zip_path": loc["zip_path"],
            "internal_path": loc["internal_path"],
        })
    df = pd.DataFrame(records)
    print(f"MRI-available samples in ZIP index: {len(df)}")

    # Inherit SPARROW test PATNOs
    sparrow_test_patnos = get_sparrow_test_patnos(
        sparrow_json_dir, test_size, val_size, random_state
    )

    test_df = df[df["patno"].isin(sparrow_test_patnos)]
    trainval_df = df[~df["patno"].isin(sparrow_test_patnos)]
    print(f"  Test  (SPARROW PATNOs with MRI): {len(test_df)}")
    print(f"  Train+val remaining:             {len(trainval_df)}")

    # Re-split train/val on remaining samples (patient-grouped, stratified)
    groups = trainval_df["patno"].tolist()
    labels = trainval_df["label"].tolist()

    group_to_counts: dict = {}
    for g, lbl in zip(groups, labels):
        group_to_counts.setdefault(g, Counter())[lbl] += 1

    unique_groups = list(group_to_counts.keys())
    group_labels_tv = [group_to_counts[g].most_common(1)[0][0] for g in unique_groups]

    val_relative = val_size / (1 - test_size)
    train_groups, val_groups = train_test_split(
        unique_groups,
        test_size=val_relative,
        stratify=group_labels_tv,
        random_state=random_state,
    )
    train_df = trainval_df[trainval_df["patno"].isin(train_groups)]
    val_df = trainval_df[trainval_df["patno"].isin(val_groups)]

    print(f"  Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    def to_samples(sub_df):
        return sub_df[["zip_path", "internal_path", "label", "patno"]].to_dict("records")

    return to_samples(train_df), to_samples(val_df), to_samples(test_df)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def build_resnet10():
    return resnet10(spatial_dims=3, n_input_channels=1, num_classes=NUM_CLASSES,
                    pretrained=False)


class SwinUNETRClassifier(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, pretrained_weights=None):
        super().__init__()
        self.backbone = SwinUNETR(
            in_channels=1,
            out_channels=14,
            feature_size=48,
            use_checkpoint=True,    # reduces peak memory during backward
        )
        if pretrained_weights:
            ckpt = torch.load(pretrained_weights, map_location="cpu", weights_only=False)
            # Checkpoint keys are "swinViT.*"; strip prefix and load into swinViT directly.
            state = ckpt.get("state_dict", ckpt)
            swin_state = {k.replace("swinViT.", "", 1): v
                          for k, v in state.items() if k.startswith("swinViT.")}
            missing, unexpected = self.backbone.swinViT.load_state_dict(swin_state, strict=False)
            print(f"Loaded Swin UNETR pretrained weights from {pretrained_weights} "
                  f"(missing={len(missing)}, unexpected={len(unexpected)})")

        self.pool = nn.AdaptiveAvgPool3d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        # swinViT returns list of feature maps; take the bottleneck (last)
        feats = self.backbone.swinViT(x, self.backbone.normalize)
        return self.head(self.pool(feats[-1]))


# ---------------------------------------------------------------------------
# Class weights
# ---------------------------------------------------------------------------

def compute_class_weights(samples: list, device: torch.device) -> torch.Tensor:
    counts = Counter(s["label"] for s in samples)
    total = sum(counts.values())
    weights = torch.tensor(
        [total / (NUM_CLASSES * counts.get(i, 1)) for i in range(NUM_CLASSES)],
        dtype=torch.float32,
        device=device,
    )
    return weights


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(y_true, y_pred) -> dict:
    bac = balanced_accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    labels = list(range(NUM_CLASSES))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    total = cm.sum()
    ppvs, npvs = [], []
    for i in range(NUM_CLASSES):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = total - (tp + fp + fn)
        ppvs.append(tp / (tp + fp) if (tp + fp) > 0 else 0.0)
        npvs.append(tn / (tn + fn) if (tn + fn) > 0 else 0.0)
    return {
        "balanced_accuracy": float(bac),
        "macro_f1": float(f1),
        "mean_ppv": float(np.mean(ppvs)),
        "mean_npv": float(np.mean(npvs)),
    }


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def run_epoch(model, loader, criterion, device, train: bool, optimizer=None, scaler=None):
    model.train(train)
    total_loss = 0.0
    all_preds, all_labels = [], []

    with torch.set_grad_enabled(train):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with autocast():
                logits = model(images)
                loss = criterion(logits, labels)

            if train:
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            total_loss += loss.item() * len(labels)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    bac = balanced_accuracy_score(all_labels, all_preds)
    return avg_loss, bac


def train_model(cfg: dict, train_samples, val_samples, device):
    model_name = cfg["model"]
    pretrained = cfg.get("swin_pretrained_weights", None)
    epochs = cfg.get("epochs", 100)
    patience = cfg.get("patience", 20)
    batch_size = cfg.get("batch_size", 16)
    lr = cfg.get("lr", 1e-4)
    weight_decay = cfg.get("weight_decay", 1e-4)
    num_workers = cfg.get("num_workers", 4)
    checkpoint_dir = cfg.get("checkpoint_dir", "checkpoints/3d")
    encoder_freeze_epochs = cfg.get("encoder_freeze_epochs", 0)

    os.makedirs(checkpoint_dir, exist_ok=True)

    train_tf = build_transforms(train=True)
    val_tf = build_transforms(train=False)

    train_ds = MRI3DDataset(train_samples, train_tf)
    val_ds = MRI3DDataset(val_samples, val_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)

    # Build model
    if model_name == "resnet10":
        model = build_resnet10()
    elif model_name == "swin_unetr":
        model = SwinUNETRClassifier(pretrained_weights=pretrained)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    model = model.to(device)

    # Class-weighted loss
    class_weights = compute_class_weights(train_samples, device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Optimizer — optionally separate LR for encoder vs head (Swin pretrained)
    if model_name == "swin_unetr" and pretrained and encoder_freeze_epochs > 0:
        head_params = list(model.head.parameters()) + list(model.pool.parameters())
        optimizer = torch.optim.AdamW(head_params, lr=lr, weight_decay=weight_decay)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = GradScaler()

    best_val_bac = -1.0
    best_epoch = 0
    no_improve = 0
    best_ckpt = os.path.join(checkpoint_dir, f"{model_name}_best.pt")

    print(f"\nTraining {model_name} for up to {epochs} epochs "
          f"(patience={patience}) on device {device}")
    print(f"  train={len(train_samples)}, val={len(val_samples)}")

    for epoch in range(1, epochs + 1):
        # Unfreeze encoder after warm-up (Swin pretrained only)
        if (model_name == "swin_unetr" and pretrained
                and encoder_freeze_epochs > 0
                and epoch == encoder_freeze_epochs + 1):
            print(f"  Epoch {epoch}: unfreezing encoder for end-to-end fine-tuning")
            backbone_lr = cfg.get("backbone_lr", lr * 0.5)
            optimizer = torch.optim.AdamW([
                {"params": model.backbone.parameters(), "lr": backbone_lr},
                {"params": list(model.pool.parameters()) + list(model.head.parameters()),
                 "lr": lr},
            ], weight_decay=weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=epochs - epoch
            )

        train_loss, train_bac = run_epoch(model, train_loader, criterion,
                                          device, train=True,
                                          optimizer=optimizer, scaler=scaler)
        val_loss, val_bac = run_epoch(model, val_loader, criterion,
                                      device, train=False)
        scheduler.step()

        print(f"  Epoch {epoch:3d}/{epochs}  "
              f"train_loss={train_loss:.4f} train_bac={train_bac:.4f}  "
              f"val_loss={val_loss:.4f}  val_bac={val_bac:.4f}")

        if val_bac > best_val_bac:
            best_val_bac = val_bac
            best_epoch = epoch
            no_improve = 0
            torch.save(model.state_dict(), best_ckpt)
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stopping at epoch {epoch} (best val BAC={best_val_bac:.4f} at epoch {best_epoch})")
                break

    print(f"\nBest val BAC: {best_val_bac:.4f} at epoch {best_epoch}")
    # Reload best checkpoint
    model.load_state_dict(torch.load(best_ckpt, map_location=device))
    return model


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_3d(model, test_samples, device, batch_size=8, num_workers=4):
    test_tf = build_transforms(train=False)
    test_ds = MRI3DDataset(test_samples, test_tf)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)

    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device, non_blocking=True)
            with autocast():
                logits = model(images)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    metrics = compute_metrics(all_labels, all_preds)
    metrics["n_test"] = len(all_labels)
    metrics["per_class_n"] = {
        LABEL_NAMES[i]: int(sum(1 for l in all_labels if l == i))
        for i in range(NUM_CLASSES)
    }
    return metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Path to JSON config file")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    # Build data splits
    train_samples, val_samples, test_samples = build_samples(
        zip_index_path=cfg["zip_index_path"],
        sparrow_json_dir=cfg["sparrow_json_dir"],
        test_size=cfg.get("test_size", 0.1),
        val_size=cfg.get("val_size", 0.1),
        random_state=cfg.get("random_state", 42),
    )

    # Train
    model = train_model(cfg, train_samples, val_samples, device)

    # Evaluate on test set
    test_batch = cfg.get("batch_size", 8)
    metrics = evaluate_3d(model, test_samples, device, batch_size=test_batch)

    print("\n=== Test Results ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    # Save results
    out_dir = cfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    model_name = cfg["model"]
    out_path = os.path.join(out_dir, f"{model_name}_results.json")
    with open(out_path, "w") as f:
        json.dump({"config": cfg, "metrics": metrics}, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
