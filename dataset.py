import json
import os
from collections import Counter
import torch
import argparse
from typing import Dict, List, Any, Optional
from torch.utils.data import Dataset, DataLoader
from utils import print_gpu_mem, load_model, build_preprocessor, load_patient_jsons
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from orchestrator import orchestrator
from sklearn.model_selection import train_test_split
import pandas as pd

class PatientDataset(Dataset):
    """Dataset class to load and process patient data from JSON files."""
    
    def __init__(self, data_dir: str):
        """Initialize the dataset by loading all JSON files from the specified directory.
        
        Args:
            data_dir: Directory containing patient JSON files
        """
        self.data_dir = data_dir
        self.file_paths = []
        self.patient_data = []
        self.patient_ids = []
        self.inference_mode = False
        
        # Load all JSON files in the directory
        for filename in os.listdir(data_dir):
            if filename.endswith(".json"):
                file_path = os.path.join(data_dir, filename)
                try:
                    with open(file_path, 'r') as f:
                        data = json.load(f)
                    
                    # Extract patient information from filename
                    base_filename = os.path.basename(filename)
                    name_without_ext, _ = os.path.splitext(base_filename)
                    parts = name_without_ext.split("_")
                    
                    patient_info = {
                        "filepath": file_path,
                        "filename": filename,
                        "parts": parts
                    }

                    # Add diagnosis value to patient data
                    diagnosis_map = {
                        0: 'Healthy Control',
                        1: 'Slow Progressing Parkinsons',
                        2: 'Moderate Progressing Parkinsons',
                        3: 'Fast Progressing Parkinsons'
                    } 
                    diagnosis_val = parts[2]
                    try:
                        diag_numeric = int(float(diagnosis_val))
                        diagnosis_str = diagnosis_map.get(diag_numeric, "Unknown")
                    except Exception:
                        diag_numeric = "unknown"
                        diagnosis_str = "Unknown"

                    data["Diagnosis"] = {
                        "numeric": diag_numeric,
                        "string": diagnosis_str
                    }
                    
                    self.file_paths.append(file_path)
                    self.patient_data.append(data)
                    self.patient_ids.append(patient_info)
                    
                except json.JSONDecodeError as e:
                    print(f"Error reading {filename}: {e}")

    def get_targets(self) -> List[int]:
        """Get the target labels for each patient based on their diagnosis."""
        return [data["Diagnosis"]["numeric"] for data in self.patient_data]
    
    def set_data_splits(self, test_size: float = 0.2, val_size: float = 0.1, random_state: Optional[int] = None) -> None:
        """
        Perform a stratified, group-aware split (by patient) into train/val/test.

        Ensures that patient IDs in the test set are not shared with those in
        the training or validation sets, avoiding leakage when multiple
        timepoints exist per patient. Splitting is stratified at the patient
        group level using the majority label per patient.

        Args:
            test_size: Proportion of the dataset to include in the test split.
            val_size: Proportion of the dataset to include in the validation split (relative to the total dataset).
            random_state: Controls the shuffling applied to the data before splitting for reproducibility.
        Sets:
            self.train_idx, self.val_idx, self.test_idx: Lists of indices for each split.
        """
        # Prepare indices, labels, and group IDs (patient IDs)
        labels = self.get_targets()
        indices = list(range(len(self.patient_data)))

        # Derive a patient identifier from the filename prefix before the first underscore
        # Fallback to the filename (without extension) if parts are missing
        groups = []
        for info in self.patient_ids:
            filename = info.get("filename")
            name_without_ext, _ = os.path.splitext(os.path.basename(filename)) if filename else ("", "")
            parts = info.get("parts") or name_without_ext.split("_")
            patient_group = parts[0] if parts else name_without_ext
            groups.append(patient_group)

        # Build patient-level labels using majority vote across that patient's timepoints
        group_to_label_counts: Dict[str, Counter] = {}
        for idx, group in enumerate(groups):
            if group not in group_to_label_counts:
                group_to_label_counts[group] = Counter()
            group_to_label_counts[group][labels[idx]] += 1

        unique_groups = list(group_to_label_counts.keys())
        group_labels = [group_to_label_counts[g].most_common(1)[0][0] for g in unique_groups]

        # First split at the group level: train+val groups vs test groups
        train_val_groups, test_groups = train_test_split(
            unique_groups,
            test_size=test_size,
            stratify=group_labels,
            random_state=random_state
        )

        # Compute validation size relative to the remaining (train_val) groups
        val_relative = val_size / (1 - test_size)

        # Build labels for train_val groups for stratification
        train_val_group_labels = [group_to_label_counts[g].most_common(1)[0][0] for g in train_val_groups]

        # Second split at the group level: train groups vs val groups
        train_groups, val_groups = train_test_split(
            train_val_groups,
            test_size=val_relative,
            stratify=train_val_group_labels,
            random_state=random_state
        )

        # Map group splits back to sample indices
        train_idx = [i for i, g in enumerate(groups) if g in set(train_groups)]
        val_idx = [i for i, g in enumerate(groups) if g in set(val_groups)]
        test_idx = [i for i, g in enumerate(groups) if g in set(test_groups)]

        # Assign splits to instance variables
        self.train_idx = train_idx
        self.val_idx = val_idx
        self.test_idx = test_idx

        print(f"Data split into {len(self.train_idx)} training, {len(self.val_idx)} validation, and {len(self.test_idx)} testing samples.")

    def get_data_splits(self):
        """Return the indices for training, validation, and test sets."""
        return self.train_idx, self.val_idx, self.test_idx

    def set_inference_mode(self, inference_mode: bool = True) -> None:
        """Set the dataset to inference mode to return patient idx and time point filename."""
        self.inference_mode = inference_mode
        self.rag_flag = True # Debugging flag to indicate RAG mode TODO: remove this for final version
        if self.rag_flag:
            # If RAG is enabled, initialize similarity pipeline
            if not hasattr(self, 'pipeline'):
                self.init_similarity_pipeline()

    # Functions added for RAG experiments
    def init_similarity_pipeline(self, k=5):
        """
        Fit a nearest‐neighbors pipeline on df_train.
        
        Returns:
            pipeline       : a fitted Pipeline (preprocessor + NN)
            train_fnames   : list of `fname` values in the same order as df_train
        """
        # 0) Create a DataFrame from the patient data
        df = load_patient_jsons(self.data_dir)
        y = df["Diagnosis__numeric"].astype(int).values
        X = df.drop(columns=["Diagnosis__numeric"])
        df_train, df_test, y_train, y_test = train_test_split(X, y, test_size=0.1, stratify=y, random_state=42)
        self.df_full = pd.concat([df_train, df_test], axis=0).copy()
        df_train = self.df_full.iloc[self.train_idx].copy()

        # 1) build & fit preprocessor on train
        preprocessor = build_preprocessor(df_train)
        
        # 2) create NN, ask for k+1 so we can filter out self‐match later
        nn = NearestNeighbors(n_neighbors=k+1, metric="euclidean")
        
        # 3) assemble pipeline and fit (no y needed)
        self.pipeline = Pipeline([
            ("preproc", preprocessor),
            ("nn",      nn)
        ])
        self.pipeline.fit(df_train)
        
        # 4) capture train fnames for later lookup
        self.train_fnames = df_train["fname"].tolist()
    
    def get_topk_similar(self, fname, k=5):
        """
        Given a patient `fname`, return the top-k most similar train‐set fnames.
        
        Args:
        pipeline     : the Pipeline returned by init_similarity_pipeline
        train_fnames : list of fnames from the training set (same order as NN fit)
        df_full      : full DataFrame (to look up the query row by fname)
        fname        : the fname of the query patient
        k            : how many neighbors to return
        
        Returns:
        List of up to k fnames (strings) from the train set.
        """
        # 1) locate the query row
        query_row = self.df_full.loc[self.df_full["fname"] == fname]
        if query_row.empty:
            raise ValueError(f"fname {fname!r} not found in df_full")
        
        # 2) transform it
        X_new = self.pipeline.named_steps["preproc"].transform(query_row)
        
        # 3) kneighbors on the NN step
        distances, indices = self.pipeline.named_steps["nn"].kneighbors(
            X_new, n_neighbors=k+1
        )
        
        # 4) map indices → fnames, drop self‐match if present
        neighbors = [
            self.train_fnames[i]
            for i in indices[0]
            if self.train_fnames[i] != fname
        ]
        # TODO: Check if indices[0][0] is the query itself, if so, remove it
        return (neighbors[:k],indices)
    
    def __len__(self) -> int:
        return len(self.patient_data)
    
    def __getitem__(self, idx):
        # Return the patient data
        if isinstance(idx, int):
            if self.inference_mode:
                return {
                    "patient_data": self.patient_data[idx],
                    "patient_info": self.patient_ids[idx]
                }
            else:
                return self.patient_data[idx]
        elif isinstance(idx, list):
            return [self.patient_data[i] for i in idx]