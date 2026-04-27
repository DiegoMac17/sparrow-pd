# benchmark_ml.py

import os
import json
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report, balanced_accuracy_score, f1_score, confusion_matrix

import xgboost as xgb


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
            records.append(flat)

    df = pd.DataFrame(records)
    return df


def evaluate_model(model, X_test, y_test):
    """
    Given a fitted model and test split, compute accuracy, ROC-AUC,
    and print a classification report. Returns a dict of metrics.
    """
    y_pred = model.predict(X_test)
    try:
        y_proba = model.predict_proba(X_test)
    except AttributeError:
        # Some classifiers may not have predict_proba; skip AUC
        y_proba = None

    metrics = {}
    metrics["accuracy"] = accuracy_score(y_test, y_pred)

    if y_proba is not None:
        metrics["roc_auc"] = roc_auc_score(y_test, y_proba, multi_class='ovr', average='weighted')
    else:
        metrics["roc_auc"] = None

    metrics["classification_report"] = classification_report(y_test, y_pred, output_dict=True)

    metrics["balanced_accuracy"] = balanced_accuracy_score(y_test, y_pred)
    metrics["f1_score"] = f1_score(y_test, y_pred, average='macro')
    labels = np.unique(y_test)
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    total = cm.sum()

    ppvs = []
    npvs = []
    for i, _ in enumerate(labels):
        TP = cm[i, i]
        FP = cm[:, i].sum() - TP
        FN = cm[i, :].sum() - TP
        TN = total - (TP + FP + FN)

        ppv = TP / (TP + FP) if (TP + FP) > 0 else 0.0
        npv = TN / (TN + FN) if (TN + FN) > 0 else 0.0

        ppvs.append(ppv)
        npvs.append(npv)

    metrics["mean_ppv"] = np.mean(ppvs)
    metrics["mean_npv"] = np.mean(npvs)
    return metrics


def run_ml_benchmark(config: dict):
    """
    Runs SVM, RandomForest, and XGBoost baselines on the data defined by config.
    Expects config to contain:
      - "input_dir": directory of patient JSON files
      - "output_dir": directory to save baseline metrics (will be created if needed)
      - "test_size": float (0 < test_size < 1), e.g. 0.2
      - "val_size": float (0 < val_size < 1), e.g. 0.1
      - "random_state": int (default: 42)
      - (optional) "tune": bool (if True, perform GridSearchCV; default: True)
    """
    # -------------------------------
    # 1. Read configuration
    # -------------------------------
    input_dir = config["input_dir"]
    output_dir = config["output_dir"]
    test_size = config.get("test_size", 0.2)
    val_size = config.get("val_size", 0.1)
    random_state = config.get("random_state", 42)
    tune = config.get("tune", False)

    os.makedirs(output_dir, exist_ok=True)

    # -------------------------------
    # 2. Load JSONs into DataFrame
    # -------------------------------
    df = load_patient_jsons(input_dir)

    # Drop samples with missing data
    df = df.dropna()

    # Separate features and label
    X_full = df.drop(columns=["Diagnosis__numeric"])
    y_full = df["Diagnosis__numeric"].values
    

    # Drop text column if it exists
    text_cols = [col for col in X_full.columns if col.startswith("Imaging__MRI report")]
    if text_cols:
        X_full = X_full.drop(columns=text_cols)
    else:
        text_cols = []

    # -------------------------------
    # 3. Identify feature columns
    # -------------------------------
    # Categorical columns: Demographic__Sex, Demographic__Race, plus any other non-numeric except Imaging__MRI report
    categorical_cols = []
    for col in X_full.columns:
        if col.startswith("Demographic__Sex") or col.startswith("Demographic__Race"):
            categorical_cols.append(col)

    # Genetics fields: binary map ("present"/"not present")
    genetics_cols = [col for col in X_full.columns if col.startswith("Genetics__")]
    for col in genetics_cols:
        X_full[col] = X_full[col].map({"present": 1, "not present": 0}).fillna(0).astype(int)

    # Numerical columns: all Demographic numeric + Clinical + Cognitive
    num_cols = []
    # We consider any column with numeric dtype (after genetics mapping) except Imaging__MRI report
    for col in X_full.columns:
        if col in genetics_cols:
            continue
        if col == "Imaging__MRI report":
            continue
        if col in categorical_cols:
            continue
        # Try converting to float; if fails, skip
        try:
            X_full[col].astype(float)
            num_cols.append(col)
        except Exception:
            pass

    # Text column
    # text_cols = ["Imaging__MRI report"]

    # -------------------------------
    # 4. Train/Validation/Test Split
    # -------------------------------
    # First split: Train vs Temp (val+test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X_full, y_full,
        test_size=(test_size + val_size),
        stratify=y_full,
        random_state=random_state
    )
    # Second split: Validation vs Test from X_temp
    relative_test_size = test_size / (test_size + val_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=relative_test_size,
        stratify=y_temp,
        random_state=random_state
    )

    # -------------------------------
    # 5. Define Preprocessing Pipelines
    # -------------------------------
    # Numeric transformer
    numeric_transformer = Pipeline([
        ("scaler", StandardScaler())
    ])

    # Categorical transformer
    categorical_transformer = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Text transformer
    text_transformer = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            stop_words="english"
        ))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, categorical_cols),
            # ("text", text_transformer, text_cols)
        ],
        remainder="drop"
    )

    # -------------------------------
    # 6. Define Model Pipelines
    # -------------------------------
    svm_pipeline = Pipeline([
        ("preproc", preprocessor),
        ("svc", SVC(probability=True, kernel="rbf", random_state=random_state))
    ])

    rf_pipeline = Pipeline([
        ("preproc", preprocessor),
        ("rf", RandomForestClassifier(n_estimators=100, random_state=random_state))
    ])

    xgb_pipeline = Pipeline([
        ("preproc", preprocessor),
        ("xgb", xgb.XGBClassifier(
            objective="binary:logistic",
            n_estimators=100,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=random_state
        ))
    ])

    # -------------------------------
    # 7. (Optional) Hyperparameter Grids
    # -------------------------------
    svm_param_grid = {
        "svc__C": [0.1, 1, 10],
        "svc__gamma": ["scale", "auto"],
    }

    rf_param_grid = {
        "rf__n_estimators": [100, 200],
        "rf__max_depth": [None, 10, 20],
    }

    xgb_param_grid = {
        "xgb__learning_rate": [0.01, 0.1],
        "xgb__n_estimators": [100, 200],
        "xgb__max_depth": [3, 6],
    }

    # -------------------------------
    # 8. Fit / Tune / Evaluate
    # -------------------------------
    baseline_metrics = {}

    # --- 8.1 SVM ---
    if tune:
        svm_search = GridSearchCV(
            svm_pipeline,
            param_grid=svm_param_grid,
            cv=5,
            scoring="roc_auc",
            n_jobs=-1,
            verbose=1
        )
        svm_search.fit(X_train, y_train)
        svm_best = svm_search.best_estimator_
        baseline_metrics["SVM__best_params"] = svm_search.best_params_
        baseline_metrics["SVM__cv_score"] = svm_search.best_score_
    else:
        svm_best = svm_pipeline.fit(X_train, y_train)

    svm_results = evaluate_model(svm_best, X_test, y_test)
    baseline_metrics["SVM__test_accuracy"] = svm_results["accuracy"]
    baseline_metrics["SVM__test_roc_auc"] = svm_results["roc_auc"]
    baseline_metrics["SVM__classification_report"] = svm_results["classification_report"]
    baseline_metrics["SVM__balanced_accuracy"] = svm_results["balanced_accuracy"]
    baseline_metrics["SVM__f1_score"] = svm_results["f1_score"]
    baseline_metrics["SVM__mean_ppv"] = svm_results["mean_ppv"]
    baseline_metrics["SVM__mean_npv"] = svm_results["mean_npv"]

    # --- 8.2 Random Forest ---
    if tune:
        rf_search = GridSearchCV(
            rf_pipeline,
            param_grid=rf_param_grid,
            cv=5,
            scoring="roc_auc",
            n_jobs=-1,
            verbose=1
        )
        rf_search.fit(X_train, y_train)
        rf_best = rf_search.best_estimator_
        baseline_metrics["RF__best_params"] = rf_search.best_params_
        baseline_metrics["RF__cv_score"] = rf_search.best_score_
    else:
        rf_best = rf_pipeline.fit(X_train, y_train)

    rf_results = evaluate_model(rf_best, X_test, y_test)
    baseline_metrics["RF__test_accuracy"] = rf_results["accuracy"]
    baseline_metrics["RF__test_roc_auc"] = rf_results["roc_auc"]
    baseline_metrics["RF__classification_report"] = rf_results["classification_report"]
    baseline_metrics["RF__balanced_accuracy"] = rf_results["balanced_accuracy"]
    baseline_metrics["RF__f1_score"] = rf_results["f1_score"]
    baseline_metrics["RF__mean_ppv"] = rf_results["mean_ppv"]
    baseline_metrics["RF__mean_npv"] = rf_results["mean_npv"]

    # --- 8.3 XGBoost ---
    if tune:
        xgb_search = GridSearchCV(
            xgb_pipeline,
            param_grid=xgb_param_grid,
            cv=5,
            scoring="roc_auc",
            n_jobs=-1,
            verbose=1
        )
        xgb_search.fit(X_train, y_train)
        xgb_best = xgb_search.best_estimator_
        baseline_metrics["XGB__best_params"] = xgb_search.best_params_
        baseline_metrics["XGB__cv_score"] = xgb_search.best_score_
    else:
        xgb_best = xgb_pipeline.fit(X_train, y_train)

    xgb_results = evaluate_model(xgb_best, X_test, y_test)
    baseline_metrics["XGB__test_accuracy"] = xgb_results["accuracy"]
    baseline_metrics["XGB__test_roc_auc"] = xgb_results["roc_auc"]
    baseline_metrics["XGB__classification_report"] = xgb_results["classification_report"]
    baseline_metrics["XGB__balanced_accuracy"] = xgb_results["balanced_accuracy"]
    baseline_metrics["XGB__f1_score"] = xgb_results["f1_score"]
    baseline_metrics["XGB__mean_ppv"] = xgb_results["mean_ppv"]
    baseline_metrics["XGB__mean_npv"] = xgb_results["mean_npv"]

    # -------------------------------
    # 9. Save Metrics to JSON
    # -------------------------------
    metrics_path = os.path.join(output_dir, "baseline_metrics.json")
    with open(metrics_path, "w") as fw:
        json.dump(baseline_metrics, fw, indent=2)

    print(f"Baseline metrics written to {metrics_path}")
    return baseline_metrics


# If you want to allow running this file directly, uncomment below:
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run ML baselines (SVM, RF, XGB) on patient data")
    parser.add_argument("--config", type=str, default="/path/to/sparrow/configs/benchmarks/ml_benchmark_config.json",
                        help="Path to JSON config file containing input_dir, output_dir, test_size, val_size, random_state, (optional) tune")
    args = parser.parse_args()

    with open(args.config, "r") as cf:
        cfg = json.load(cf)
    run_ml_benchmark(cfg)
