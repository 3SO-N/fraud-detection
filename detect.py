"""
Credit Card Fraud Detection — Imbalanced Classification
Handles extreme class imbalance with SMOTE + class weights.
Compares Random Forest, XGBoost, and Logistic Regression on PR-AUC.

Author: Asim Almuayqili
"""

import warnings
warnings.filterwarnings("ignore")

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    confusion_matrix, precision_recall_curve,
    average_precision_score, roc_auc_score, classification_report
)
from imblearn.over_sampling import SMOTE
import xgboost as xgb

# ── Config ───────────────────────────────────────────────────────────────────
RANDOM_STATE    = 42
TEST_SIZE       = 0.20
FRAUD_RATIO     = 0.005   # ~0.5% fraud — realistic for financial data
N_SAMPLES       = 50_000
DATA_PATH       = "data/fraud_data.csv"
FIGURES_DIR     = "outputs/figures"
os.makedirs(FIGURES_DIR, exist_ok=True)

plt.rcParams.update({"figure.dpi": 150, "font.size": 11})

# ── 1. Generate / Load Realistic Fraud Dataset ───────────────────────────────
def load_data():
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        print(f"Loaded from {DATA_PATH}")
    else:
        print("Generating synthetic fraud dataset ...")
        X, y = make_classification(
            n_samples=N_SAMPLES,
            n_features=28,
            n_informative=15,
            n_redundant=5,
            weights=[1 - FRAUD_RATIO, FRAUD_RATIO],
            flip_y=0.001,
            random_state=RANDOM_STATE,
        )
        cols = [f"V{i}" for i in range(1, 29)] + ["Amount"]
        # Add Amount column (log-normal, realistic transaction amounts in SAR)
        amount = np.random.lognormal(mean=4.5, sigma=1.5, size=N_SAMPLES)
        df = pd.DataFrame(np.column_stack([X, amount]), columns=cols)
        df["Class"] = y
        os.makedirs("data", exist_ok=True)
        df.to_csv(DATA_PATH, index=False)
        print(f"  Saved to {DATA_PATH}")

    fraud   = df["Class"].sum()
    total   = len(df)
    print(f"Dataset: {total} transactions — {fraud} fraud ({fraud/total*100:.2f}%)")
    return df


# ── 2. Class Distribution Plot ────────────────────────────────────────────────
def plot_distribution(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Class Distribution & Transaction Amounts", fontsize=14, fontweight="bold")

    counts = df["Class"].value_counts()
    axes[0].bar(["Legitimate", "Fraud"], counts.values,
                color=["#2ECC71", "#E74C3C"], edgecolor="white", linewidth=0.8)
    axes[0].set_ylabel("Count")
    axes[0].set_title("Transaction Class Distribution")
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 50, f"{v:,}\n({v/len(df)*100:.2f}%)",
                     ha="center", fontsize=10)

    # Amount distribution by class
    for label, color, name in [(0, "#2ECC71", "Legitimate"), (1, "#E74C3C", "Fraud")]:
        subset = df[df["Class"] == label]["Amount"]
        axes[1].hist(np.log1p(subset), bins=40, alpha=0.6, color=color,
                     label=name, edgecolor="white")
    axes[1].set_xlabel("log(Amount + 1)")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Transaction Amount Distribution (log scale)")
    axes[1].legend()

    plt.tight_layout()
    path = f"{FIGURES_DIR}/01_class_distribution.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ── 3. Preprocessing + SMOTE ─────────────────────────────────────────────────
def preprocess(df):
    X = df.drop("Class", axis=1)
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    scaler  = StandardScaler()
    X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns)
    X_test  = pd.DataFrame(scaler.transform(X_test),      columns=X.columns)

    print(f"  Before SMOTE — Fraud: {y_train.sum()} / {len(y_train)}")
    smote   = SMOTE(random_state=RANDOM_STATE, k_neighbors=5)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    print(f"  After  SMOTE — Fraud: {y_resampled.sum()} / {len(y_resampled)}")

    return X_resampled, X_test, y_resampled, y_test


# ── 4. Train & Evaluate ───────────────────────────────────────────────────────
def train_models(X_train, X_test, y_train, y_test):
    scale_pos = (y_train == 0).sum() / (y_train == 1).sum()

    models = {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1
        ),
        "XGBoost": xgb.XGBClassifier(
            scale_pos_weight=scale_pos, n_estimators=200,
            max_depth=6, learning_rate=0.1,
            random_state=RANDOM_STATE, eval_metric="logloss",
            use_label_encoder=False
        ),
    }

    results = {}
    print("\n-- Model Results ------------------------------------------")
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        results[name] = {
            "model":     model,
            "precision": precision_score(y_test, y_pred),
            "recall":    recall_score(y_test, y_pred),
            "f1":        f1_score(y_test, y_pred),
            "pr_auc":    average_precision_score(y_test, y_proba),
            "roc_auc":   roc_auc_score(y_test, y_proba),
            "y_pred":    y_pred,
            "y_proba":   y_proba,
        }
        r = results[name]
        print(f"  {name:<22} P={r['precision']:.4f}  R={r['recall']:.4f}  "
              f"F1={r['f1']:.4f}  PR-AUC={r['pr_auc']:.4f}")
    return results


# ── 5. Confusion Matrices ─────────────────────────────────────────────────────
def plot_confusion_matrices(results, y_test):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("Confusion Matrices", fontsize=14, fontweight="bold")

    for ax, (name, res) in zip(axes, results.items()):
        cm = confusion_matrix(y_test, res["y_pred"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Legit", "Fraud"],
                    yticklabels=["Legit", "Fraud"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"{name}\nF1={res['f1']:.3f}  PR-AUC={res['pr_auc']:.3f}")

    plt.tight_layout()
    path = f"{FIGURES_DIR}/02_confusion_matrices.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ── 6. Precision-Recall Curves ────────────────────────────────────────────────
def plot_pr_curves(results, y_test):
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#3498DB", "#E74C3C", "#2ECC71"]

    for (name, res), color in zip(results.items(), colors):
        precision, recall, _ = precision_recall_curve(y_test, res["y_proba"])
        ax.plot(recall, precision, color=color, linewidth=2,
                label=f"{name} (AP={res['pr_auc']:.3f})")

    baseline = y_test.mean()
    ax.axhline(baseline, color="gray", linestyle="--", linewidth=1,
               label=f"Baseline (AP={baseline:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves — Fraud Detection")
    ax.legend(fontsize=10)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])

    plt.tight_layout()
    path = f"{FIGURES_DIR}/03_pr_curves.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 57)
    print("  Credit Card Fraud Detection")
    print("=" * 57)

    df = load_data()

    print("\n[1/4] Plotting class distribution ...")
    plot_distribution(df)

    print("\n[2/4] Preprocessing + SMOTE ...")
    X_train, X_test, y_train, y_test = preprocess(df)

    print("\n[3/4] Training & evaluating models ...")
    results = train_models(X_train, X_test, y_train, y_test)

    best = max(results, key=lambda n: results[n]["pr_auc"])
    print(f"\n  Best model by PR-AUC: {best}")
    print(f"\n  Classification Report ({best}):")
    print(classification_report(y_test, results[best]["y_pred"],
                                target_names=["Legitimate", "Fraud"]))

    print("[4/4] Saving plots ...")
    plot_confusion_matrices(results, y_test)
    plot_pr_curves(results, y_test)

    print("\n" + "=" * 57)
    print("  Done. Figures saved to outputs/figures/")
    print("=" * 57)
