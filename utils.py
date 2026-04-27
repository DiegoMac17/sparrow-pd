from __future__ import annotations
from typing import List, Dict, Any, Optional
import torch, subprocess, re, json, os
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import numpy as np
import pandas as pd

def print_gpu_mem():
    print("GPU memory usage:")
    for i in range(torch.cuda.device_count()):
        alloc = torch.cuda.memory_allocated(i) / (1024**2)
        reserved = torch.cuda.memory_reserved(i) / (1024**2)
        print(f"  GPU {i}: allocated={alloc:.2f}MB reserved={reserved:.2f}MB")

def select_gpu(num_gpus=1,verbose=False):
    # Run the nvidia-smi command to get GPU information
    result = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader'], capture_output=True, text=True)
    print(result.stdout)

    # Parse the output to get GPU index and memory usage
    gpu_info = result.stdout.strip().split('\n')
    gpu_info = [info.split(',') for info in gpu_info]
    gpu_info = [(info[0], int(info[1].split()[0])) for info in gpu_info]

    # Sort the GPU info based on memory usage
    sorted_gpu_info = sorted(gpu_info, key=lambda x: x[1])

    if verbose:
        # Print the GPU info with least memory usage
        for gpu in sorted_gpu_info:
            print(f"GPU {gpu[0]}: Memory Usage {gpu[1]} MB")
    
    # Select the first num_gpus GPUs with least memory usage
    selected_gpus = [gpu[0] for gpu in sorted_gpu_info[:num_gpus]]
    return selected_gpus

def load_model(model_name, eval_mode=True):
    if model_name == "deepseek-Llama-70B":
        print("Loading DeepSeek-R1-Distill-Llama-70B model...")
        model_name = "deepseek-ai/DeepSeek-R1-Distill-Llama-70B"
    elif model_name == "Llama-3.2-11B":
        print("Loading meta-llama/Llama-3.2-11B-Vision-Instruct model...")
        model_name = "meta-llama/Llama-3.2-11B-Vision-Instruct"
    elif model_name == "Llama-3.3-70B":
        print("Loading meta-llama/Llama-3.3-70B-Instruct model...")
        model_name = "meta-llama/Llama-3.3-70B-Instruct"
    elif model_name == "deepseek-Qwen-32B":
        print("Loading DeepSeek-R1-Distill-Qwen-32B model...")
        model_name = "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B"
    elif model_name == "deepseek-Qwen-7B":
        print("Loading DeepSeek-R1-Distill-Qwen-7B model...")
        model_name = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
    elif model_name == "Qwen3-30B-A3B":
        print("Loading Qwen/Qwen3-30B-A3B model...")
        model_name = "Qwen/Qwen3-30B-A3B"
    elif model_name == "ibm-fms/Bamba-9B-v1":
        print("Loading ibm-fms/Bamba-9B-v1 model...")
        model_name = "ibm-fms/Bamba-9B-v1"
    elif model_name == "openbiollm-llama3-70B":
        print("Loading aaditya/OpenBioLLM-Llama3-70B model...")
        model_name = "aaditya/OpenBioLLM-Llama3-70B"
    elif model_name == "deepseek-Qwen3-8B":
        print("Loading DeepSeek-R1-0528-Qwen3-8B...")
        model_name = "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"
    elif model_name == "medgemma-4B-it":
        print("Loading medgemma-4B-it model...")
        model_name = "google/medgemma-4b-it"
    elif model_name == "medgemma-27B":
        print("Loading medgemma-27B model...")
        model_name = "google/medgemma-27b-text-it"
    elif model_name == "deepseek-Qwen2.5-1.5B":
        print("Loading DeepSeek-R1-Distill-Qwen2.5-1.5B model...")
        model_name = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    else:
        raise ValueError(f"Model {model_name} not recognized. Please choose a valid model.")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto")
    print_gpu_mem()
    model.eval() if eval_mode else model.train()  # Set model to evaluation mode
    print('#'*40)
    print('Success model loaded!')
    return tokenizer, model

# --------------------------------------------------------------------------- #
# Dataset and Dataloader functions
# --------------------------------------------------------------------------- #

def json_collate_fn(batch, inference_mode=False):
    return [item for item in batch]

def json_collate_fn_inference(batch):
    # batch is a list of items returned by __getitem__
    # each item is e.g. {"patient_data": {...}, "patient_info": {...}}
    # so we just re-aggregate them into lists (or leave them as-is)
    return {
        "patient_data": [item["patient_data"] for item in batch],
        "patient_info": [item["patient_info"] for item in batch],
    }

def extract_new_context(text: str) -> str:
    """
    Extracts the content inside quotes following the 'new_context' key.

    Args:
        text (str): The long string to search within.

    Returns:
        str: The extracted context string, or an empty string if not found.
    """
    match = re.search(r'"new_context"\s*:\s*"([^"]+)"', text)
    if match:
        return match.group(1)
    else:
        return ""
    
# --------------------------------------------------------------------------- #
# Reward functions – For RL training
# --------------------------------------------------------------------------- #
FORMAT_PATTERN = re.compile(r"^<think>.*?</think><answer>.*?</answer>$", re.S)

def format_reward_func(completions: List[str], **_) -> List[float]:
    """+1 if the answer respects the <think></think><answer></answer> format."""
    return [1.0 if FORMAT_PATTERN.match(c) else 0.0 for c in completions]


def accuracy_reward_func(
    completions: List[str],
    ground_truth: List[str],
    **_
) -> List[float]:
    """
    +1 if the content boxed in \\boxed{…} exactly matches the ground-truth answer.
    The ground-truth list is provided automatically by the trainer (see run_rl).
    """
    extracted = [
        (re.search(r"\\boxed\{(.*?)\}", c) or re.search(r"<answer>(.*?)</answer>", c))
        for c in completions
    ]
    preds = [m.group(1).strip() if m else "" for m in extracted]
    return [1.0 if p == gt else 0.0 for p, gt in zip(preds, ground_truth)]

# --------------------------------------------------------------------------- #
# Utility Config Functions
# --------------------------------------------------------------------------- #

def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from a JSON file."""
    try:
        with open(config_path, 'r') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading config file: {e}")
        return {}

def get_default_config() -> Dict[str, Any]:
    """Return default configuration dictionary."""
    return {
        "mode": "rl",
        "model_name": "deepseek-Qwen-7B",
        "input_dir": '/path/to/sparrow/results/json',
        "output_dir": '/path/to/sparrow/results/json_out_new',
        "batch_size": 1,
        "num_gpus_avail": 8,
        "gpu_nums": None,
        "learning_rate": 5e-5,
        "epochs": 1,
        "eval": False,
        "eval_only": False,
        "single_modality": None,
        "test_size": 0.1,
        "val_size": 0.1,
        "rl_config": {
            "max_prompt_length": 512,
            "max_completion_len": 128,
            "num_generations": 4,
            "reward_weights": [0.8, 0.2],
            "logging_steps": 10
        },
        "icl_config": {
            "context_save_interval": 5
        }
    }

def merge_configs(args, base_config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Merge command line arguments with config file."""
    # Start with default config
    config = get_default_config()
    
    # Update with base_config if provided
    if base_config:
        config.update(base_config)
    
    # Load config from file if provided
    if hasattr(args, 'config') and args.config:
        file_config = load_config(args.config)
        config.update(file_config)
    
    # Override with command line arguments if provided
    for arg, value in vars(args).items():
        if arg != 'config' and value is not None:
            config[arg] = value
    
    return config

# --------------------------------------------------------------------------- #
# Utility functions for RAG
def build_preprocessor(X_full):
    """
    Build preprocessing pipeline based on the feature types in X_full,
    with:
      - mean‐imputation (rounded to int) for numerics
      - mode‐imputation for categoricals
    """
    # Drop MRI‐report text columns
    text_cols = [c for c in X_full.columns if c.startswith("Imaging__MRI report")]
    X_full = X_full.drop(columns=text_cols, errors="ignore")
    
    # Categorical columns (demographics)
    categorical_cols = [
        c for c in X_full.columns
        if c.startswith("Demographic__Sex") or c.startswith("Demographic__Race")
    ]
    
    # Genetics → binary map + fill missing as 0
    genetics_cols = [c for c in X_full.columns if c.startswith("Genetics__")]
    for col in genetics_cols:
        X_full[col] = (
            X_full[col]
            .map({"present": 1, "not present": 0})
            .fillna(0)
            .astype(int)
        )
    
    # Identify remaining numeric columns
    num_cols = []
    for col in X_full.columns:
        if col in genetics_cols or col in categorical_cols or col in ('fname', 'patient_id'):
            continue
        try:
            X_full[col].astype(float)
            num_cols.append(col)
        except Exception:
            pass
    
    # Numeric pipeline: mean‐impute → round to int → scale
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("round_to_int", FunctionTransformer(lambda arr: np.round(arr).astype(int), validate=False)),
        ("scaler", StandardScaler()),
    ])
    
    # Categorical pipeline: mode‐impute → one‐hot encode
    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop"
    )
def load_patient_jsons(json_dir):
    """
    Reads all .json files in json_dir and returns a DataFrame
    with one row per patient and flattened columns.
    """
    records = []
    for fname in os.listdir(json_dir):
        if not fname.endswith(".json"):
            continue
        fullpath = os.path.join(json_dir, fname)
        with open(fullpath, 'r') as f:
            data = json.load(f)
            flat = {}
            for modality, subdict in data.items():
                if isinstance(subdict, dict):
                    for k, v in subdict.items():
                        flat[f"{modality}__{k}"] = v
                else:
                    flat[modality] = subdict

                # Add diagnosis value to patient data
                base_filename = os.path.basename(fname)
                name_without_ext, _ = os.path.splitext(base_filename)
                parts = name_without_ext.split("_")
                diag_numeric = int(float(parts[2]))
                flat["Diagnosis__numeric"] = diag_numeric
                flat["fname"] = fname
                flat["patient_id"] = name_without_ext  # Use filename without extension as patient ID
            records.append(flat)

    df = pd.DataFrame(records)
    return df