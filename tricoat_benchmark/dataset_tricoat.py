import os
import json
from typing import Dict, List, Optional

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader, Subset


class PatientDataset(Dataset):
    """
    A PyTorch Dataset that:
    1. Reads patient JSONs from a directory and flattens into a DataFrame,
    2. Identifies feature modalities (numeric, categorical, genetics, text),
    3. Splits the dataset once into train/val/test (storing indices),
    4. Fits preprocessors on the training set,
    5. Transforms all patients and groups features by modality,
    6. Provides get_ids(split_name) to retrieve sample indices for each split,
    7. __getitem__ returns modality‐specific tensors and label for a chosen split.
    """

    def __init__(
        self,
        json_dir: str,
        test_size: float = 0.1,
        val_size: float = 0.1,
        random_state: int = 42,
        split: str = "train",
    ):
        """
        Args:
            json_dir (str): Directory containing patient JSON files.
            test_size (float): Fraction of total patients to reserve for the test set.
            val_size (float): Fraction of total patients to reserve for the validation set.
            random_state (int): Seed for reproducible splits.
            split (str): One of {"train", "val", "test"}. Determines which split this Dataset will serve.
        """
        assert split in {"train", "val", "test"}, "split must be 'train', 'val', or 'test'"
        self.json_dir = json_dir
        self.test_size = test_size
        self.val_size = val_size
        self.random_state = random_state
        self.split = split

        # 1. Load & flatten JSONs into a DataFrame
        df = self._load_patient_jsons(json_dir)  # contains "Diagnosis__numeric"
        df = df.dropna().reset_index(drop=True)

        # 2. Separate label and raw features
        self.labels_full = df["Diagnosis__numeric"].astype(int).to_numpy()  # shape: (N,)
        X_full = df.drop(columns=["Diagnosis__numeric"])

        # 3. Identify text columns (e.g., Imaging__MRI report)
        self.text_cols = [col for col in X_full.columns if col.startswith("Imaging__MRI report")]
        if self.text_cols:
            X_text_full = X_full[self.text_cols].astype(str)  # DataFrame of shape (N, 1)
        else:
            X_text_full = None

        # 4. Work on non-text columns to classify numeric / categorical / genetics
        X_nontext_full = X_full.drop(columns=self.text_cols) if self.text_cols else X_full.copy()

        # 5. Identify genetics columns and map {"present":1, "not present":0}
        self.genetics_cols = [col for col in X_nontext_full.columns if col.startswith("Genetics__")]
        for col in self.genetics_cols:
            X_nontext_full[col] = X_nontext_full[col].map({"present": 1, "not present": 0}).fillna(0).astype(int)

        # 6. Identify categorical columns (e.g. Demographic__Sex, Demographic__Race)
        self.categorical_cols = [
            col for col in X_nontext_full.columns
            if (col.startswith("Demographic__Sex") or col.startswith("Demographic__Race"))
        ]

        # 7. Identify numeric columns: those convertible to float and not in genetics nor categorical
        self.numeric_cols: List[str] = []
        for col in X_nontext_full.columns:
            if col in self.genetics_cols or col in self.categorical_cols:
                continue
            try:
                X_nontext_full[col].astype(float)
                self.numeric_cols.append(col)
            except Exception:
                continue

        # 8. Determine all modality prefixes (everything before "__"), excluding "Diagnosis"
        self.modalities = sorted({
            col.split("__")[0]
            for col in X_full.columns
            if col != "Diagnosis__numeric"
        })

        # 9. Create a global index array and do a two‐stage stratified split
        n_samples = len(df)
        all_indices = np.arange(n_samples)

        # First: train vs temp (val+test)
        train_idx, temp_idx, y_train, y_temp = train_test_split(
            all_indices,
            self.labels_full,
            test_size=(test_size + val_size),
            stratify=self.labels_full,
            random_state=random_state
        )
        # Second: val vs test from temp
        relative_test_size = test_size / (test_size + val_size)
        val_idx, test_idx, y_val, y_test = train_test_split(
            temp_idx,
            y_temp,
            test_size=relative_test_size,
            stratify=y_temp,
            random_state=random_state
        )

        self.split_indices = {
            "train": np.sort(train_idx),
            "val": np.sort(val_idx),
            "test": np.sort(test_idx)
        }

        # 10. Fit preprocessors on the training subset
        # Extract DataFrames for train-nontext and train-text
        X_train_nontext = X_nontext_full.iloc[train_idx].reset_index(drop=True)
        if X_text_full is not None:
            X_train_text = X_text_full.iloc[train_idx].reset_index(drop=True)
        else:
            X_train_text = None

        # Numeric scaler
        self.scaler = StandardScaler()
        if self.numeric_cols:
            X_train_numeric = X_train_nontext[self.numeric_cols].astype(float)
            self.scaler.fit(X_train_numeric)
        else:
            self.scaler = None

        # OneHot encoder
        if self.categorical_cols:
            self.ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            X_train_cat = X_train_nontext[self.categorical_cols].astype(str)
            self.ohe.fit(X_train_cat)
        else:
            self.ohe = None

        # TF-IDF for text
        if self.text_cols:
            # Assume a single text column, e.g. "Imaging__MRI report"
            self.tfidf = TfidfVectorizer(
                max_features=5000,
                ngram_range=(1, 2),
                stop_words="english"
            )
            self.tfidf.fit(X_train_text[self.text_cols[0]].tolist())
        else:
            self.tfidf = None

        # 11. Transform all patients (full dataset) into numeric, categorical, genetics, text arrays
        # Numeric full
        if self.numeric_cols:
            X_num_full = self.scaler.transform(
                X_nontext_full[self.numeric_cols].astype(float)
            )  # shape: (N, n_numeric)
        else:
            X_num_full = np.zeros((n_samples, 0), dtype=float)

        # Categorical full
        if self.categorical_cols:
            X_cat_full = self.ohe.transform(
                X_nontext_full[self.categorical_cols].astype(str)
            )  # shape: (N, n_onehot)
        else:
            X_cat_full = np.zeros((n_samples, 0), dtype=float)

        # Genetics full
        if self.genetics_cols:
            X_gen_full = X_nontext_full[self.genetics_cols].astype(float).to_numpy()  # shape: (N, n_genetics)
        else:
            X_gen_full = np.zeros((n_samples, 0), dtype=float)

        # Text full
        if (X_text_full is not None) and (self.tfidf is not None):
            X_txt_full = self.tfidf.transform(
                X_text_full[self.text_cols[0]].tolist()
            ).toarray()  # shape: (N, n_tfidf)
        else:
            X_txt_full = np.zeros((n_samples, 0), dtype=float)

        # 12. Group features by modality for the full dataset
        # We need to identify, for each modality, which columns (from numeric, cat, gen, txt) correspond to it
        # Precompute feature-name → index mappings for numeric, categorical, genetics
        numeric_name_to_idx = {name: idx for idx, name in enumerate(self.numeric_cols)}
        if self.categorical_cols:
            cat_feature_names = self.ohe.get_feature_names_out(self.categorical_cols)
        else:
            cat_feature_names = np.array([], dtype=str)
        genetics_name_to_idx = {name: idx for idx, name in enumerate(self.genetics_cols)}

        self.modalities_data_full: Dict[str, np.ndarray] = {}
        for mod in self.modalities:
            # 12a. Collect column names for this modality from X_nontext_full (non-text columns)
            mod_nontext_cols = [c for c in X_nontext_full.columns if c.startswith(f"{mod}__")]

            # Among those, find which are numeric / categorical / genetics
            mod_num_cols = [c for c in mod_nontext_cols if c in self.numeric_cols]
            mod_num_indices = [numeric_name_to_idx[c] for c in mod_num_cols] if mod_num_cols else []

            mod_cat_cols = [c for c in mod_nontext_cols if c in self.categorical_cols]
            # For each categorical column c, find its one‐hot output columns: 
            #   cat_feature_names look like "Demographic__Sex_female", etc.
            mod_ohe_indices: List[int] = []
            if mod_cat_cols and len(cat_feature_names) > 0:
                for ohe_idx, fname in enumerate(cat_feature_names):
                    # fname is like "Demographic__Sex_female" or "Demographic__Race_Asian", etc.
                    # If it starts with any of the mod_cat_cols + "_", include it
                    if any(fname.startswith(f"{c}_") for c in mod_cat_cols):
                        mod_ohe_indices.append(ohe_idx)

            mod_gen_cols = [c for c in mod_nontext_cols if c in self.genetics_cols]
            mod_gen_indices = [genetics_name_to_idx[c] for c in mod_gen_cols] if mod_gen_cols else []

            # Text: if this modality has the text column (e.g. "Imaging__MRI report"), include all tfidf dims
            mod_txt_cols = [c for c in self.text_cols if c.startswith(f"{mod}__")]
            if mod_txt_cols and X_txt_full.shape[1] > 0:
                mod_txt_indices = list(range(X_txt_full.shape[1]))
            else:
                mod_txt_indices = []

            # Now slice each full array:
            parts: List[np.ndarray] = []
            if mod_num_indices:
                parts.append(X_num_full[:, mod_num_indices])  # shape (N, len(mod_num_indices))
            if mod_ohe_indices:
                parts.append(X_cat_full[:, mod_ohe_indices])  # shape (N, len(mod_ohe_indices))
            if mod_gen_indices:
                parts.append(X_gen_full[:, mod_gen_indices])  # shape (N, len(mod_gen_indices))
            if mod_txt_indices:
                parts.append(X_txt_full[:, mod_txt_indices])  # shape (N, n_tfidf)

            if parts:
                self.modalities_data_full[mod] = np.concatenate(parts, axis=1)
            else:
                # If modality has no features, assign an empty array with shape (N, 0)
                self.modalities_data_full[mod] = np.zeros((n_samples, 0), dtype=float)

        # 13. Finally, set up this Dataset instance to use only the requested split
        self.ids = self.split_indices[self.split]  # array of global indices for this split
        self.n_samples = len(self.ids)

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int):
        """
        Returns:
            (modalities_dict, label_tensor) where:
              - modalities_dict: { modality_name: torch.FloatTensor of shape (n_features_mod,) }
              - label_tensor: torch.LongTensor (0 or 1)
        """
        global_idx = self.ids[idx]
        sample: Dict[str, torch.FloatTensor] = {}
        for mod in self.modalities:
            arr = self.modalities_data_full[mod][global_idx]  # 1D NumPy array
            sample[mod] = torch.from_numpy(arr.astype(np.float32))
        label = torch.tensor(self.labels_full[global_idx], dtype=torch.long)
        return sample, label

    def get_ids(self, split_name: str) -> np.ndarray:
        """
        Return the array of global indices (into the full dataset) for the requested split.

        Args:
            split_name (str): One of {"train", "val", "test"}.

        Returns:
            np.ndarray of shape (n_split_samples,) containing indices into the full patient list.
        """
        if split_name not in self.split_indices:
            raise ValueError(f"Invalid split_name '{split_name}'. Must be one of {list(self.split_indices.keys())}.")
        return self.split_indices[split_name]

    @staticmethod
    def _load_patient_jsons(json_dir: str) -> pd.DataFrame:
        """
        Reads all .json files in json_dir and returns a DataFrame
        with one row per patient and flattened columns.

        The filename is expected to have the numeric diagnosis as the third underscore part,
        e.g. "patient_123_1.json" → Diagnosis__numeric = 1
        """
        records = []
        for fname in os.listdir(json_dir):
            if not fname.endswith(".json"):
                continue
            fullpath = os.path.join(json_dir, fname)
            with open(fullpath, "r") as f:
                data = json.load(f)
            flat: Dict[str, object] = {}
            for modality, subdict in data.items():
                if isinstance(subdict, dict):
                    for k, v in subdict.items():
                        flat[f"{modality}__{k}"] = v
                else:
                    flat[modality] = subdict
            # Extract numeric diagnosis from filename
            base = os.path.basename(fname)
            name_no_ext, _ = os.path.splitext(base)
            parts = name_no_ext.split("_")
            try:
                diag_numeric = int(float(parts[2]))
            except Exception:
                raise ValueError(f"Filename '{fname}' must encode diagnosis as third underscore‐separated part.")
            flat["Diagnosis__numeric"] = diag_numeric
            records.append(flat)

        df = pd.DataFrame(records)
        return df


# %%%%
# Example usage:
# if __name__ == "__main__":
#     # Instantiate once (loads all patients, fits preprocessors, creates splits)
#     train_dataset = PatientDataset(
#         json_dir="/path/to/sparrow/results/json",
#         test_size=0.1,
#         val_size=0.1,
#         random_state=42,
#         split="train"
#     )

#     train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)

#     for batch_mods, batch_labels in train_loader:
#         print(batch_mods)  # Dict of modality tensors





# def load_patient_jsons(json_dir):
#     """
#     Reads all .json files in json_dir and returns a DataFrame
#     with one row per patient and flattened columns.
#     """
#     records = []
#     for fname in os.listdir(json_dir):
#         if not fname.endswith(".json"):
#             continue
#         fullpath = os.path.join(json_dir, fname)
#         with open(fullpath, 'r') as f:
#             data = json.load(f)
#             flat = {}
#             for modality, subdict in data.items():
#                 if isinstance(subdict, dict):
#                     for k, v in subdict.items():
#                         flat[f"{modality}__{k}"] = v
#                 else:
#                     flat[modality] = subdict

#                 # Add diagnosis value to patient data
#                 base_filename = os.path.basename(fname)
#                 name_without_ext, _ = os.path.splitext(base_filename)
#                 parts = name_without_ext.split("_")
#                 diag_numeric = int(float(parts[2]))
#                 flat["Diagnosis__numeric"] = diag_numeric
#             records.append(flat)

#     df = pd.DataFrame(records)
#     return df


# if __name__ == "__main__":
#     df = load_patient_jsons(input_dir)

#     # Drop samples with missing data
#     df = df.dropna()

#     # Separate features and label
#     X_full = df.drop(columns=["Diagnosis__numeric"])
#     y_full = df["Diagnosis__numeric"].values
    

#     # Drop text column if it exists
#     text_cols = [col for col in X_full.columns if col.startswith("Imaging__MRI report")]
#     if text_cols:
#         X_full = X_full.drop(columns=text_cols)
#     else:
#         text_cols = []

#     # -------------------------------
#     # 3. Identify feature columns
#     # -------------------------------
#     # Categorical columns: Demographic__Sex, Demographic__Race, plus any other non-numeric except Imaging__MRI report
#     categorical_cols = []
#     for col in X_full.columns:
#         if col.startswith("Demographic__Sex") or col.startswith("Demographic__Race"):
#             categorical_cols.append(col)

#     # Genetics fields: binary map ("present"/"not present")
#     genetics_cols = [col for col in X_full.columns if col.startswith("Genetics__")]
#     for col in genetics_cols:
#         X_full[col] = X_full[col].map({"present": 1, "not present": 0}).fillna(0).astype(int)

#     # Numerical columns: all Demographic numeric + Clinical + Cognitive
#     num_cols = []
#     # We consider any column with numeric dtype (after genetics mapping) except Imaging__MRI report
#     for col in X_full.columns:
#         if col in genetics_cols:
#             continue
#         if col == "Imaging__MRI report":
#             continue
#         if col in categorical_cols:
#             continue
#         # Try converting to float; if fails, skip
#         try:
#             X_full[col].astype(float)
#             num_cols.append(col)
#         except Exception:
#             pass

#     # Text column
#     # text_cols = ["Imaging__MRI report"]

#     # -------------------------------
#     # 4. Train/Validation/Test Split
#     # -------------------------------
#     # First split: Train vs Temp (val+test)
#     X_train, X_temp, y_train, y_temp = train_test_split(
#         X_full, y_full,
#         test_size=(test_size + val_size),
#         stratify=y_full,
#         random_state=random_state
#     )
#     # Second split: Validation vs Test from X_temp
#     relative_test_size = test_size / (test_size + val_size)
#     X_val, X_test, y_val, y_test = train_test_split(
#         X_temp, y_temp,
#         test_size=relative_test_size,
#         stratify=y_temp,
#         random_state=random_state
#     )

#     # -------------------------------
#     # 5. Define Preprocessing Pipelines
#     # -------------------------------
#     # Numeric transformer
#     numeric_transformer = Pipeline([
#         ("scaler", StandardScaler())
#     ])

#     # Categorical transformer
#     categorical_transformer = Pipeline([
#         ("onehot", OneHotEncoder(handle_unknown="ignore"))
#     ])

#     # Text transformer
#     text_transformer = Pipeline([
#         ("tfidf", TfidfVectorizer(
#             max_features=5000,
#             ngram_range=(1, 2),
#             stop_words="english"
#         ))
#     ])