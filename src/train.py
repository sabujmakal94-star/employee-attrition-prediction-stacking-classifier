"""Employee Attrition Prediction using Multi-Level Stacking Classifier."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

sns.set_theme(style="whitegrid", palette="deep")


def run_pipeline(project_dir: Path | None = None) -> dict[str, Any]:
    root = project_dir or Path(__file__).resolve().parent.parent
    df = pd.read_csv(root / "data" / "employee_attrition_stacking.csv")
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    X = df.drop(columns=["attrition"])
    y = (df["attrition"] == "Yes").astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    cat_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()
    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    prep = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )

    base_estimators = [
        ("RandomForest", RandomForestClassifier(n_estimators=220, max_depth=12, random_state=42, n_jobs=-1)),
        ("GradientBoosting", GradientBoostingClassifier(n_estimators=180, learning_rate=0.06, max_depth=3, random_state=42)),
        ("XGBoost", XGBClassifier(n_estimators=220, learning_rate=0.05, max_depth=3, subsample=0.85, eval_metric="logloss", random_state=42, n_jobs=-1)),
        ("MLP", MLPClassifier(hidden_layer_sizes=(48, 24), max_iter=400, early_stopping=True, random_state=42)),
    ]

    stacking_clf = StackingClassifier(
        estimators=base_estimators,
        final_estimator=LogisticRegression(max_iter=1000, C=1.0, random_state=42),
        cv=5,
        stack_method="predict_proba",
        n_jobs=-1,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    roc_data = {}
    fitted = {}

    for name, est in base_estimators + [("StackingClassifier", stacking_clf)]:
        pipe = Pipeline([("prep", prep), ("clf", est)])
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        prob = pipe.predict_proba(X_test)[:, 1]
        pred = (prob >= 0.5).astype(int)
        cv_auc = float(cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1).mean())
        auc_val = round(float(roc_auc_score(y_test, prob)), 4)
        rows.append(
            {
                "model": name,
                "accuracy": round(float(accuracy_score(y_test, pred)), 4),
                "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
                "roc_auc": auc_val,
                "pr_auc": round(float(average_precision_score(y_test, prob)), 4),
                "cv_5fold_roc_auc": round(cv_auc, 4),
            }
        )
        fpr, tpr, _ = roc_curve(y_test, prob)
        roc_data[name] = (fpr, tpr, auc_val)

    comp_df = pd.DataFrame(rows).sort_values("roc_auc", ascending=False)
    comp_df.to_csv(out_dir / "model_comparison.csv", index=False)

    meta_clf = fitted["StackingClassifier"].named_steps["clf"].final_estimator_
    meta_weights = pd.DataFrame(
        {
            "base_learner": [n for n, _ in base_estimators],
            "meta_coef": np.round(meta_clf.coef_[0], 4),
        }
    )
    meta_weights.to_csv(out_dir / "meta_learner_weights.csv", index=False)

    # Optimal F1 threshold for Stacking Classifier
    stack_prob = fitted["StackingClassifier"].predict_proba(X_test)[:, 1]
    prec_c, rec_c, thresh = precision_recall_curve(y_test, stack_prob)
    f1_c = 2 * (prec_c[:-1] * rec_c[:-1]) / np.maximum(prec_c[:-1] + rec_c[:-1], 1e-12)
    best_thresh = float(thresh[int(np.argmax(f1_c))])

    # Plot 1: ROC Curves & Meta-Learner Weights
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, (fpr, tpr, auc_val) in roc_data.items():
        axes[0].plot(fpr, tpr, linewidth=1.9, label=f"{name} ({auc_val:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1)
    axes[0].set_title("ROC Curves: Base Models vs Stacking Classifier")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8.5, loc="lower right")

    sns.barplot(data=meta_weights, x="base_learner", y="meta_coef", hue="base_learner", legend=False, palette="magma", ax=axes[1])
    axes[1].set_title("Logistic Regression Meta-Learner Coefficients")
    axes[1].set_ylabel("Meta-Weight")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(out_dir / "stacking_roc_and_weights.png", dpi=150)
    plt.close(fig)

    # Plot 2: Confusion Matrix & Model ROC-AUC Comparison
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    cm = confusion_matrix(y_test, (stack_prob >= best_thresh).astype(int))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Stay", "Attrition"], yticklabels=["Stay", "Attrition"], ax=axes[0])
    axes[0].set_title(f"Stacking Confusion Matrix (Threshold = {best_thresh:.2f})")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    sns.barplot(data=comp_df, x="roc_auc", y="model", hue="model", legend=False, palette="crest", ax=axes[1])
    axes[1].set_title("Test ROC-AUC Comparison")
    axes[1].set_xlim(0.6, 1.0)
    axes[1].set_ylabel("")
    fig.tight_layout()
    fig.savefig(out_dir / "stacking_confusion_and_auc.png", dpi=150)
    plt.close(fig)

    results = {
        "dataset_shape": list(df.shape),
        "attrition_rate": round(float(y.mean()), 4),
        "optimal_f1_threshold": round(best_thresh, 3),
        "meta_weights": meta_weights.to_dict(orient="records"),
        "models": comp_df.to_dict(orient="records"),
    }
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("Pipeline complete. Comparison:")
    print(comp_df.to_string(index=False))
    return results


if __name__ == "__main__":
    run_pipeline()
