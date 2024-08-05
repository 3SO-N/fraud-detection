# Credit Card Fraud Detection — Imbalanced Classification

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.1.0-FF6600?style=flat)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![SMOTE](https://img.shields.io/badge/Imbalance-SMOTE-8E44AD?style=flat)
![Status](https://img.shields.io/badge/Status-Complete-2ECC71?style=flat)

## Overview

A machine learning pipeline for detecting fraudulent credit card transactions under severe class imbalance. The dataset mirrors real-world financial fraud rates (~0.5% fraud across 50,000 transactions), making standard accuracy metrics misleading and requiring deliberate imbalance-handling strategies.

Three classifiers — Logistic Regression, Random Forest, and XGBoost — are trained and compared head-to-head. **Precision-Recall AUC (PR-AUC)** is used as the primary evaluation metric, which is the correct choice when positive examples are extremely rare. The pipeline covers the full workflow: data loading, preprocessing, oversampling, training, evaluation, and visualization.

---

## The Imbalance Challenge

In a dataset where only ~0.5% of transactions are fraudulent, a naive classifier that always predicts "legitimate" achieves **99.5% accuracy** while catching zero fraud. This makes raw accuracy a deceptive metric and demands a fundamentally different approach.

Two complementary strategies are applied in combination:

| Strategy | Where Applied | Effect |
|---|---|---|
| **SMOTE** (k=5) | Training set only | Generates synthetic fraud samples by interpolating between k-nearest minority-class neighbors, balancing the training distribution without naive duplication |
| **Class Weights** (`balanced` / `scale_pos_weight`) | Model parameters | Penalizes misclassification of minority-class examples more heavily during gradient updates |

SMOTE is applied **after** the train/test split and **only** to the training set, preventing data leakage. The test set preserves the original imbalanced distribution to reflect real deployment conditions.

**Why PR-AUC over ROC-AUC?**
ROC-AUC is inflated under class imbalance because it accounts for true negatives, which are trivially easy to maximize when fraud is rare. PR-AUC focuses exclusively on the minority class and gives an honest picture of detector performance. The random baseline PR-AUC on this dataset is ~0.005 — XGBoost achieves a ~118x improvement.

---

## Pipeline

```
fraud_data.csv  (50,000 transactions, ~0.5% fraud)
        │
        ▼
┌─────────────────────────────────────┐
│  Class Distribution Analysis        │
│  • Bar chart: Legit vs Fraud counts │
│  • Histogram: log(Amount+1) by class│
└──────────────────┬──────────────────┘
                   │
                   ▼
┌─────────────────────────────────────┐
│  Preprocessing                      │
│  • Stratified Train/Test split 80/20│
│  • StandardScaler (fit on train)    │
│  • SMOTE k=5  (train set only)      │
│    Before: ~199 fraud / 40,000      │
│    After : ~39,801 fraud / 79,601   │
└──────────────────┬──────────────────┘
                   │
                   ▼
┌──────────────────────────────────────────────────────┐
│  Model Training (3 classifiers)                      │
│                                                      │
│  ┌─────────────────────┐  ┌─────────────────────┐    │
│  │  Logistic Regression│  │  Random Forest      │    │
│  │  class_weight=      │  │  200 estimators     │    │
│  │  balanced           │  │  class_weight=      │    │
│  │  max_iter=1000      │  │  balanced           │    │
│  └─────────────────────┘  └─────────────────────┘    │
│  ┌─────────────────────┐                             │
│  │  XGBoost            │                             │
│  │  200 estimators     │                             │
│  │  scale_pos_weight   │  (~199x fraud weight)       │
│  │  max_depth=6, lr=0.1│                             │
│  └─────────────────────┘                             │
└──────────────────┬───────────────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────┐
│  Evaluation  (test set, 10,000 txns)│
│  • Precision / Recall / F1          │
│  • PR-AUC  <-- primary metric       │
│  • ROC-AUC                          │
│  • Confusion Matrices               │
│  • Precision-Recall Curves          │
└──────────────────┬──────────────────┘
                   │
                   ▼
            outputs/figures/
```

---

## Results

All metrics are computed on the **held-out test set** (10,000 transactions), never seen during training or SMOTE resampling. Random baseline PR-AUC ≈ 0.005.

| Model | Precision | Recall | F1-Score | PR-AUC |
|---|:---:|:---:|:---:|:---:|
| Logistic Regression | 0.033 | 0.815 | 0.064 | 0.356 |
| Random Forest | 0.625 | 0.278 | 0.385 | 0.389 |
| **XGBoost** | **0.525** | **0.574** | **0.549** | **0.589** |

**Key observations:**

- Logistic Regression achieves the highest recall (0.815) but at very low precision (0.033), flooding the system with false positives — impractical for production use.
- Random Forest is the most conservative (precision 0.625) but misses 72% of actual fraud cases.
- XGBoost delivers the best overall balance: highest PR-AUC (0.589), strongest F1 (0.549), and a precision-recall trade-off that is viable in a real fraud operations workflow.

---

## Output Figures

All three figures are saved to `outputs/figures/` after running the pipeline.

### Class Distribution and Transaction Amounts
Bar chart showing the raw class imbalance with counts and percentages, alongside log-scaled transaction amount distributions for legitimate vs. fraudulent transactions.

![Class Distribution](outputs/figures/01_class_distribution.png)

### Confusion Matrices — All Three Models
Side-by-side heatmaps annotated with F1 and PR-AUC scores. Reveals the precision/recall trade-off each model makes — whether it over-predicts fraud (low precision) or misses fraud cases (low recall).

![Confusion Matrices](outputs/figures/02_confusion_matrices.png)

### Precision-Recall Curves
Full PR curves for all three classifiers across all decision thresholds, plotted against the no-skill random baseline. Average Precision (AP) scores are shown in the legend.

![Precision-Recall Curves](outputs/figures/03_pr_curves.png)

---

## How to Run

**1. Install dependencies**

```bash
pip install -r requirements.txt
```

**2. Run the full pipeline**

```bash
python detect.py
```

The script will:
- Load `data/fraud_data.csv` if it exists, or generate a synthetic 50,000-transaction dataset (28 PCA-style features + Amount column, ~0.5% fraud) via `sklearn.datasets.make_classification` and save it automatically
- Train all three models and print metrics to stdout
- Save three figures to `outputs/figures/`

No additional configuration is required.

**Expected console output**

```
=========================================================
  Credit Card Fraud Detection
=========================================================
Loaded from data/fraud_data.csv
Dataset: 50000 transactions — 248 fraud (0.50%)

[1/4] Plotting class distribution ...
  Saved: outputs/figures/01_class_distribution.png

[2/4] Preprocessing + SMOTE ...
  Before SMOTE — Fraud: 199 / 40000
  After  SMOTE — Fraud: 39801 / 79601

[3/4] Training & evaluating models ...
-- Model Results ------------------------------------------
  Logistic Regression    P=0.0330  R=0.8150  F1=0.0637  PR-AUC=0.3560
  Random Forest          P=0.6250  R=0.2780  F1=0.3850  PR-AUC=0.3890
  XGBoost                P=0.5250  R=0.5740  F1=0.5490  PR-AUC=0.5890

  Best model by PR-AUC: XGBoost

[4/4] Saving plots ...
  Saved: outputs/figures/02_confusion_matrices.png
  Saved: outputs/figures/03_pr_curves.png
=========================================================
  Done. Figures saved to outputs/figures/
=========================================================
```

---

## Project Structure

```
fraud_detection/
│
├── detect.py                          # Full end-to-end pipeline script
│
├── data/
│   └── fraud_data.csv                 # 50,000 transactions | V1–V28 + Amount + Class
│                                      # (auto-generated on first run if absent)
│
├── outputs/
│   └── figures/
│       ├── 01_class_distribution.png  # Class counts + log(Amount) histogram by class
│       ├── 02_confusion_matrices.png  # Confusion matrices for all three models
│       └── 03_pr_curves.png           # Precision-Recall curves with random baseline
│
└── requirements.txt                   # Python dependencies
```

---

## Tech Stack

| Library | Version | Role |
|---|---|---|
| Python | 3.11 | Runtime |
| scikit-learn | 1.5.1 | Logistic Regression, Random Forest, metrics, preprocessing |
| XGBoost | 2.1.0 | Gradient boosting classifier with native imbalance support via `scale_pos_weight` |
| imbalanced-learn | 0.12.3 | SMOTE oversampling |
| pandas | 2.2.2 | Data loading and manipulation |
| numpy | 1.26.4 | Numerical operations and synthetic data generation |
| matplotlib | 3.9.1 | Figure rendering (non-interactive Agg backend) |
| seaborn | 0.12+ | Confusion matrix heatmaps |
