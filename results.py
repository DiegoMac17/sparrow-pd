import os
import json
import re
from collections import Counter

import pandas as pd
import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score, f1_score, confusion_matrix
)

DIAGNOSIS_MAP = {
    0: 'Healthy Control',
    1: 'Slow Progressing Parkinsons',
    2: 'Moderate Progressing Parkinsons',
    3: 'Fast Progressing Parkinsons',
}

VALID_DIAGNOSES = set(DIAGNOSIS_MAP.values())

_DIAGNOSIS_NORMALIZE = {v.lower(): v for v in VALID_DIAGNOSES}


def normalize_diagnosis(dx):
    """Normalize a raw diagnosis string to one of the four valid labels.

    Handles: case mismatches ("Healthy control"), "Diagnosis:" prefixes,
    and full reasoning text dumped into the diagnosis field.
    Returns None if dx is None or no valid label can be recovered.
    """
    if dx is None:
        return None
    cleaned = dx.strip()
    if cleaned.lower().startswith("diagnosis:"):
        cleaned = cleaned[len("diagnosis:"):].strip()
    if len(cleaned) > 80:
        for label in VALID_DIAGNOSES:
            if label.lower() in cleaned.lower():
                return label
        return None
    return _DIAGNOSIS_NORMALIZE.get(cleaned.lower(), cleaned)


def parse_filename(filename):
    """
    Given a filename of the form 'PATNO_Visit_RealDx.json',
    extract PATNO, Visit, and Real Dx.
    
    Returns:
        tuple: (PATNO, Visit, RealDx)
    """
    base_name = os.path.splitext(filename)[0]  # Remove .json
    parts = base_name.split('_')
    if len(parts) != 4:
        raise ValueError(f"Filename '{filename}' does not match the pattern 'PATNO_Visit_RealDx.json'")
    patno, visit, real_dx, _ = parts
    return patno, visit, real_dx

def load_reports_to_dataframe(directory):
    """
    Loads JSON files from the given directory and
    creates a DataFrame with columns:
      [PATNO, Visit, Real Dx, Predicted Dx, Analysis].
    
    Args:
        directory (str): Path to the directory containing the JSON files.
        fname_ending (str): The file ending to filter JSON files.
        
    Returns:
        pd.DataFrame: DataFrame containing patient info and predictions.
    """
    records = []
    for filename in os.listdir(directory):
        # if filename.endswith(fname_ending):
        file_path = os.path.join(directory, filename)
        try:
            patno, visit, real_dx = parse_filename(filename)
            with open(file_path, 'r') as f:
                data = json.load(f)
            
            # Extract predicted Dx and analysis from JSON
            predicted_dx = normalize_diagnosis(data.get("diagnosis", None))
            analysis_text = data.get("analysis", "")

            # Map real Dx from numeric to string
            real_dx = DIAGNOSIS_MAP.get(int(real_dx), real_dx)

            # Append row to our records
            records.append({
                "PATNO": patno,
                "Visit": visit,
                "Real Dx": real_dx,
                "Predicted Dx": predicted_dx,
                "Analysis": analysis_text
            })
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
    df = pd.DataFrame(records)
    return df

def compute_metrics(df):
    """
    Computes classification metrics (balanced accuracy, macro F1, PPV, NPV)
    and also returns the confusion matrix.
    
    Args:
        df (pd.DataFrame): DataFrame with columns ['Real Dx', 'Predicted Dx'].
        
    Returns:
        dict: A dictionary of metrics
        np.ndarray: The confusion matrix
        list: The sorted list of unique labels
    """
    y_true = df["Real Dx"].values
    y_pred = df["Predicted Dx"].values
    
    # Filter out rows that have None for either real or predicted
    # Also skip records where predicted diagnosis is not a string.
    valid_indices = [i for i, (rt, pdx) in enumerate(zip(y_true, y_pred))
                     if rt is not None and pdx is not None and isinstance(pdx, str)]
    if not valid_indices:
        return {}, None, []
    
    y_true = y_true[valid_indices]
    y_pred = y_pred[valid_indices]
    
    # Create sorted list of all possible labels from the data
    labels = sorted(list(set(y_true) | set(y_pred)))
    
    # Compute confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    
    # Balanced accuracy and macro F1
    balanced_acc = balanced_accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average='macro')
    
    # Calculate PPV and NPV for each class
    total = cm.sum()
    ppvs = []
    npvs = []
    for i, label in enumerate(labels):
        TP = cm[i, i]
        FP = cm[:, i].sum() - TP
        FN = cm[i, :].sum() - TP
        TN = total - (TP + FP + FN)
        
        ppv = TP / (TP + FP) if (TP + FP) > 0 else 0
        npv = TN / (TN + FN) if (TN + FN) > 0 else 0
        
        ppvs.append(ppv)
        npvs.append(npv)
    
    mean_ppv = np.mean(ppvs)
    mean_npv = np.mean(npvs)
    
    metrics = {
        "balanced_accuracy": balanced_acc,
        "macro_f1": macro_f1,
        "mean_ppv": mean_ppv,
        "mean_npv": mean_npv
    }
    return metrics, cm, labels

def compute_metrics_by_visit(df):
    """
    Computes performance metrics (balanced_accuracy, macro_f1, mean_ppv, mean_npv)
    for each visit group and overall.
    
    Returns:
        pd.DataFrame: DataFrame where each column is a visit (plus an "Overall" column)
                      and each row is a metric.
    """
    visits = sorted(df['Visit'].unique())
    metrics_names = ["balanced_accuracy", "macro_f1", "mean_ppv", "mean_npv"]
    data = {}
    for visit in visits:
        df_visit = df[df["Visit"] == visit]
        metrics, _, _ = compute_metrics(df_visit)
        if not metrics:
            metrics = {m: np.nan for m in metrics_names}
        data[visit] = [metrics.get(m, np.nan) for m in metrics_names]
    
    overall_metrics, _, _ = compute_metrics(df)
    if not overall_metrics:
        overall_metrics = {m: np.nan for m in metrics_names}
    data["Overall"] = [overall_metrics.get(m, np.nan) for m in metrics_names]
    
    metrics_df = pd.DataFrame(data, index=metrics_names)
    return metrics_df

def recode_df_to_binary(df):
    """
    Recode the 'Real Dx' and 'Predicted Dx' columns to a binary scheme:
    'Healthy Control' remains unchanged, while any other value is recoded as 'PD'.
    
    Returns:
        pd.DataFrame: A copy of the DataFrame with binary diagnosis columns.
    """
    df_binary = df.copy()
    df_binary["Real Dx"] = df_binary["Real Dx"].apply(lambda x: "Healthy Control" if x == "Healthy Control" else "PD")
    df_binary["Predicted Dx"] = df_binary["Predicted Dx"].apply(lambda x: "Healthy Control" if x == "Healthy Control" else "PD")
    return df_binary

def compute_binary_metrics_by_visit(df):
    """
    Computes binary performance metrics (balanced_accuracy, macro_f1, mean_ppv, mean_npv)
    comparing 'Healthy Control' vs 'PD' (all subtypes grouped) for each visit and overall.
    
    Returns:
        pd.DataFrame: DataFrame where each column is a visit (plus an "Overall" column)
                      and each row is a metric.
    """
    # Recode the DataFrame to binary labels
    df_binary = recode_df_to_binary(df)
    visits = sorted(df_binary['Visit'].unique())
    metrics_names = ["balanced_accuracy", "macro_f1", "mean_ppv", "mean_npv"]
    data = {}
    for visit in visits:
        df_visit = df_binary[df_binary["Visit"] == visit]
        metrics, _, _ = compute_metrics(df_visit)
        if not metrics:
            metrics = {m: np.nan for m in metrics_names}
        data[visit] = [metrics.get(m, np.nan) for m in metrics_names]
    
    overall_metrics, _, _ = compute_metrics(df_binary)
    if not overall_metrics:
        overall_metrics = {m: np.nan for m in metrics_names}
    data["Overall"] = [overall_metrics.get(m, np.nan) for m in metrics_names]
    
    metrics_df = pd.DataFrame(data, index=metrics_names)
    return metrics_df

def top_words_in_analysis(df, top_n=10):
    """
    Compute the most frequent words in the 'Analysis' column.
    
    Args:
        df (pd.DataFrame): DataFrame containing an 'Analysis' column.
        top_n (int): Number of top words to return.
        
    Returns:
        list: List of (word, count) for the top N words.
    """
    # Combine all analysis text
    all_text = " ".join(map(str, df["Analysis"]))
    # Tokenize using a simple word pattern (letters, digits, underscore)
    tokens = re.findall(r"\w+", all_text.lower())
    counter = Counter(tokens)
    return counter.most_common(top_n)

def print_confusion_matrix(cm, labels):
    """
    Helper function to print a confusion matrix in a readable format.
    """       
    if cm is None or not labels:
        print("No confusion matrix to display (no valid predictions).")
        return
    print("\nConfusion Matrix:")
    header = "     " + " ".join(f"{l:>8}" for l in labels)
    print(header)
    for i, label in enumerate(labels):
        row_counts = " ".join(f"{count:>8}" for count in cm[i])
        print(f"{label:>5} {row_counts}")

if __name__ == "__main__":
    import argparse
    
    # Uncomment below if using command-line arguments
    parser = argparse.ArgumentParser(description="Compute diagnosis metrics and analyze text from patient reports.")
    parser.add_argument("--directory", help="Directory containing JSON patient reports.", default="/path/to/sparrow/results/json_out")
    parser.add_argument("--fname_root_out", help="File name ending for experimental runs.")
    args = parser.parse_args()
    
    # For testing purposes using a Namespace:
    # args = argparse.Namespace(
    #     # directory="/path/to/sparrow/results/json_out",
    #     # directory= os.path.join(os.getcwd(),"results/qwen7b_rl"),
    #     directory=os.path.join(os.getcwd(), "results", "ICL_DS-DISTILL-LLAMA70"),
    #     # fname_ending="_DeepSeek-R1-Distill-Llama-70B.json"
    #     # fname_ending="_Llama-3.2-11B-Vision-Instruct.json"
    #     # fname_ending="_Llama-3.3-70B-Instruct"
    #     fname_ending="_deepseek-Llama-70B.json",
    #     fname_root_out = "ICL_DS-DISTILL-LLAMA70"
    # )
    
    # 1) Load data into a DataFrame
    df = load_reports_to_dataframe(args.directory)
    if df.empty:
        print("No valid patient reports found in the specified directory.")
        exit(0)
    
    # 2) Display the head of the DataFrame (for verification)
    print("DataFrame head:")
    print(df.head(), "\n")
    
    # 3) Compute overall confusion matrix & metrics (original multi-class)
    metrics, cm, labels = compute_metrics(df)
    if not metrics:
        print("No valid diagnosis data found to compute metrics.")
    else:
        print("Computed Overall Metrics:")
        for key, value in metrics.items():
            print(f"  {key}: {value}")
        print_confusion_matrix(cm, labels)
    
    # 4) Print top repeated words in Analysis
    word_counts = top_words_in_analysis(df, top_n=10)
    print("\nTop 10 most repeated words in 'Analysis':")
    for word, count in word_counts:
        print(f"  {word}: {count}")

    # 5) Save the confusion matrix with labels to a CSV file
    # cm_path = "/path/to/sparrow/results/confusion_matrix.csv"
    cm_path = os.path.join(os.getcwd(), "results/computed_metrics", "confusion_matrix_"+args.fname_root_out+".csv")
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    cm_df.to_csv(cm_path)
    print(f"Confusion matrix saved to {cm_path}")
    
    # 6) Compute and save metrics broken down by visit (original multi-class)
    metrics_by_visit_df = compute_metrics_by_visit(df)
    # metrics_by_visit_path = "/path/to/sparrow/results/metrics_by_visit_table.csv"
    metrics_by_visit_path = os.path.join(os.getcwd(), "results/computed_metrics", "metrics_by_visit_table_"+args.fname_root_out+".csv")
    metrics_by_visit_df.to_csv(metrics_by_visit_path)
    print(f"Metrics by visit table saved to {metrics_by_visit_path}")

    # 7) Compute and save binary metrics (Healthy Control vs PD) broken down by visit
    binary_metrics_by_visit_df = compute_binary_metrics_by_visit(df)
    # binary_metrics_by_visit_path = "/path/to/sparrow/results/binary_metrics_by_visit_table.csv"
    binary_metrics_by_visit_path = os.path.join(os.getcwd(), "results/computed_metrics", "binary_metrics_by_visit_table_"+args.fname_root_out+".csv")
    binary_metrics_by_visit_df.to_csv(binary_metrics_by_visit_path)
    print(f"Binary metrics by visit table (Healthy Control vs PD) saved to {binary_metrics_by_visit_path}")