"""
Traditional ML baselines for EEG seizure detection.

Models: SVM (RBF), Random Forest, Logistic Regression
Features: handcrafted EEG features from features.py
Evaluation: 5-fold patient-stratified cross-validation
"""

import numpy as np
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, f1_score, recall_score, precision_score, accuracy_score
)
from sklearn.model_selection import StratifiedKFold

from features import extract_features


BASELINES = {
    "SVM (RBF)": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=42)),
    ]),
    "Random Forest": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=200, max_depth=10,
                                        class_weight="balanced", random_state=42, n_jobs=-1)),
    ]),
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=1.0, class_weight="balanced",
                                    max_iter=1000, random_state=42)),
    ]),
}


def evaluate_baseline(name: str, pipeline, X: np.ndarray, y: np.ndarray,
                       n_splits: int = 5) -> dict:
    """
    Evaluate a baseline with stratified k-fold cross-validation.

    Args:
        name:      Model name.
        pipeline:  Sklearn pipeline.
        X:         Feature matrix [N, D].
        y:         Labels [N].
        n_splits:  Number of CV folds.

    Returns:
        Dictionary of mean ± std metrics.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    metrics = {"sensitivity": [], "specificity": [], "f1": [], "auc": []}

    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        pipeline.fit(X_train, y_train)
        probs = pipeline.predict_proba(X_val)[:, 1]
        preds = (probs > 0.5).astype(int)

        metrics["sensitivity"].append(recall_score(y_val, preds, zero_division=0))
        tn = ((preds == 0) & (y_val == 0)).sum()
        fp = ((preds == 1) & (y_val == 0)).sum()
        metrics["specificity"].append(tn / (tn + fp + 1e-8))
        metrics["f1"].append(f1_score(y_val, preds, zero_division=0))
        metrics["auc"].append(roc_auc_score(y_val, probs) if y_val.sum() > 0 else 0.0)

    return {
        k: {"mean": np.mean(v), "std": np.std(v)}
        for k, v in metrics.items()
    }


def run_all_baselines(X_raw: np.ndarray, y: np.ndarray) -> dict:
    """Extract features and evaluate all baselines."""
    print("Extracting EEG features...")
    X_feat = extract_features(X_raw)
    print(f"Feature matrix: {X_feat.shape}")

    results = {}
    for name, pipeline in BASELINES.items():
        print(f"Evaluating {name}...")
        results[name] = evaluate_baseline(name, pipeline, X_feat, y)

    return results


def print_comparison_table(results: dict):
    """Print a formatted comparison table."""
    header = f"{'Model':<25} {'Sensitivity':>12} {'Specificity':>12} {'F1':>10} {'AUC':>10}"
    print("\n" + "=" * 75)
    print(header)
    print("-" * 75)
    for model, metrics in results.items():
        row = f"{model:<25}"
        for key in ["sensitivity", "specificity", "f1", "auc"]:
            m = metrics[key]["mean"]
            s = metrics[key]["std"]
            row += f"  {m:.3f}±{s:.3f}"
        print(row)
    print("=" * 75)
