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
from sklearn.model_selection import StratifiedKFold

from features import extract_features
from metrics import binary_metrics, aggregate_folds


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
    per_fold = {"sensitivity": [], "specificity": [], "f1": [], "auc": []}

    for train_idx, val_idx in cv.split(X, y):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        pipeline.fit(X_train, y_train)
        probs = pipeline.predict_proba(X_val)[:, 1]

        fold_metrics = binary_metrics(y_val, probs)
        for k in per_fold:
            per_fold[k].append(fold_metrics[k])

    return aggregate_folds(per_fold)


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
