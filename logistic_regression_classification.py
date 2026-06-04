# -*- coding: utf-8 -*-
"""
=============================================================================
Binary Classification with Logistic Regression
Dataset: Breast Cancer Wisconsin (Diagnostic)
=============================================================================
Author  : Binary Classification Project
Date    : 2026
Purpose : Full end-to-end Logistic Regression classification pipeline
=============================================================================
"""

import sys
import io
# Force UTF-8 stdout to handle unicode symbols on Windows
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # non-interactive backend (no display needed)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
import os
import json

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, roc_auc_score,
    classification_report, ConfusionMatrixDisplay
)
from matplotlib.patches import Patch

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# Style Configuration
# ─────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0f0f1a",
    "axes.facecolor": "#1a1a2e",
    "axes.edgecolor": "#2d2d44",
    "axes.labelcolor": "#e0e0ff",
    "axes.titlecolor": "#c0b0ff",
    "axes.titlesize": 14,
    "axes.labelsize": 11,
    "xtick.color": "#a0a0cc",
    "ytick.color": "#a0a0cc",
    "text.color": "#e0e0ff",
    "grid.color": "#2d2d44",
    "grid.linestyle": "--",
    "grid.alpha": 0.5,
    "legend.facecolor": "#1a1a2e",
    "legend.edgecolor": "#3d3d5c",
    "legend.labelcolor": "#e0e0ff",
    "font.family": "DejaVu Sans",
    "figure.dpi": 150,
})

PALETTE_MAIN = ["#7c3aed", "#06b6d4"]   # purple=Malignant, cyan=Benign
PLOTS_DIR    = "plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# 1. Load Dataset
# ─────────────────────────────────────────────
print("\n" + "="*65)
print("  BINARY CLASSIFICATION -- LOGISTIC REGRESSION")
print("  Dataset: Breast Cancer Wisconsin (Diagnostic)")
print("="*65)

raw = load_breast_cancer()
df  = pd.DataFrame(raw.data, columns=raw.feature_names)
df["target"]    = raw.target
# sklearn: 0=malignant, 1=benign
df["diagnosis"] = df["target"].map({0: "Malignant", 1: "Benign"})

print(f"\n[OK] Dataset loaded: {df.shape[0]} samples, {df.shape[1]-2} features")

# ─────────────────────────────────────────────
# 2. Exploratory Data Analysis (EDA)
# ─────────────────────────────────────────────
print("\n" + "-"*65)
print("  2. EXPLORATORY DATA ANALYSIS")
print("-"*65)

print(f"\n[Shape]  Rows: {df.shape[0]}  |  Columns: {df.shape[1]}")

print("\n[Data Types]")
print(df.dtypes.value_counts())

print("\n[Missing Values]")
missing = df.isnull().sum()
if missing.any():
    print(missing[missing > 0])
else:
    print("  No missing values found.")

print("\n[Class Distribution]")
class_counts = df["diagnosis"].value_counts()
print(class_counts.to_string())
print(f"  Malignant : {class_counts.get('Malignant',0)} ({class_counts.get('Malignant',0)/len(df)*100:.1f}%)")
print(f"  Benign    : {class_counts.get('Benign',0)} ({class_counts.get('Benign',0)/len(df)*100:.1f}%)")

print("\n[Summary Statistics -- first 5 features]")
print(df.iloc[:, :5].describe().round(3).to_string())

# ── Plot 1: Class Distribution ─────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Class Distribution -- Breast Cancer Wisconsin", fontsize=16, fontweight="bold", color="#c0b0ff")

bars = axes[0].bar(class_counts.index, class_counts.values, color=PALETTE_MAIN, edgecolor="none", linewidth=0)
axes[0].set_title("Count per Class")
axes[0].set_xlabel("Diagnosis")
axes[0].set_ylabel("Count")
for bar, count in zip(bars, class_counts.values):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3,
                 str(count), ha="center", va="bottom", fontweight="bold", color="#e0e0ff")

wedges, texts, autotexts = axes[1].pie(
    class_counts.values, labels=class_counts.index,
    colors=PALETTE_MAIN, autopct="%1.1f%%",
    startangle=90, wedgeprops=dict(edgecolor="#0f0f1a", linewidth=2)
)
for at in autotexts:
    at.set_color("#0f0f1a"); at.set_fontweight("bold")
axes[1].set_title("Class Proportion")

plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/01_class_distribution.png", bbox_inches="tight")
plt.close()
print(f"\n  Saved: {PLOTS_DIR}/01_class_distribution.png")

# ── Plot 2: Feature Distributions ─────────────
features_to_plot = list(raw.feature_names[:12])
fig, axes = plt.subplots(3, 4, figsize=(18, 12))
fig.suptitle("Feature Distributions by Diagnosis", fontsize=16, fontweight="bold", color="#c0b0ff")
axes = axes.flatten()

for i, feat in enumerate(features_to_plot):
    for diag, color in zip(["Malignant", "Benign"], PALETTE_MAIN):
        data = df[df["diagnosis"] == diag][feat]
        axes[i].hist(data, bins=25, alpha=0.65, color=color, label=diag, edgecolor="none")
    axes[i].set_title(feat, fontsize=9)
    axes[i].legend(fontsize=7)

plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/02_feature_distributions.png", bbox_inches="tight")
plt.close()
print(f"  Saved: {PLOTS_DIR}/02_feature_distributions.png")

# ── Plot 3: Correlation Heatmap ────────────────
fig, ax = plt.subplots(figsize=(20, 16))
corr = df[list(raw.feature_names)].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
cmap = sns.diverging_palette(260, 20, as_cmap=True)
sns.heatmap(corr, mask=mask, cmap=cmap, center=0, annot=False,
            linewidths=0.3, linecolor="#0f0f1a", ax=ax,
            cbar_kws={"shrink": 0.8})
ax.set_title("Feature Correlation Matrix", fontsize=16, fontweight="bold", pad=20)
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/03_correlation_heatmap.png", bbox_inches="tight")
plt.close()
print(f"  Saved: {PLOTS_DIR}/03_correlation_heatmap.png")

# ── Plot 4: Box Plots ─────────────────────────
top_feats = ["mean radius", "mean texture", "mean perimeter",
             "mean area", "mean smoothness", "mean compactness"]
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.suptitle("Feature Box-Plots by Diagnosis", fontsize=16, fontweight="bold", color="#c0b0ff")
axes = axes.flatten()

for i, feat in enumerate(top_feats):
    data_m = df[df["diagnosis"] == "Malignant"][feat]
    data_b = df[df["diagnosis"] == "Benign"][feat]
    bp = axes[i].boxplot([data_m, data_b], patch_artist=True,
                         labels=["Malignant", "Benign"],
                         medianprops=dict(color="#ffffff", linewidth=2),
                         whiskerprops=dict(color="#a0a0cc"),
                         capprops=dict(color="#a0a0cc"),
                         flierprops=dict(marker="o", color="#ff6b6b", alpha=0.4, markersize=3))
    for patch, color in zip(bp["boxes"], PALETTE_MAIN):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    axes[i].set_title(feat, fontsize=9)

plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/04_box_plots.png", bbox_inches="tight")
plt.close()
print(f"  Saved: {PLOTS_DIR}/04_box_plots.png")

# ─────────────────────────────────────────────
# 3. Preprocessing
# ─────────────────────────────────────────────
print("\n" + "-"*65)
print("  3. PREPROCESSING")
print("-"*65)

X = df[list(raw.feature_names)].copy()
y = df["target"]   # 0=Malignant, 1=Benign

# Handle missing values defensively
X = X.fillna(X.median())

# Train-Test Split (80/20 stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"\n  Train set : {X_train.shape[0]} samples")
print(f"  Test  set : {X_test.shape[0]} samples")
print(f"  Train class dist  ->  Malignant: {(y_train==0).sum()}  Benign: {(y_train==1).sum()}")
print(f"  Test  class dist  ->  Malignant: {(y_test==0).sum()}   Benign: {(y_test==1).sum()}")

# Standardization — fit ONLY on train, apply to both
scaler    = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)
print("\n  [OK] StandardScaler applied (fit on train, transform on test)")

# ─────────────────────────────────────────────
# 4. Model Training
# ─────────────────────────────────────────────
print("\n" + "-"*65)
print("  4. MODEL TRAINING")
print("-"*65)

model = LogisticRegression(max_iter=1000, solver="lbfgs", C=1.0, random_state=42)
model.fit(X_train_s, y_train)
print(f"\n  [OK] LogisticRegression trained (solver=lbfgs, C=1.0, max_iter=1000)")

# 5-Fold Stratified Cross-Validation
cv        = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(model, X_train_s, y_train, cv=cv, scoring="accuracy")
print(f"\n  5-Fold CV Accuracy: {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")

# ─────────────────────────────────────────────
# 5. Predictions & Probabilities
# ─────────────────────────────────────────────
y_pred = model.predict(X_test_s)
y_prob = model.predict_proba(X_test_s)[:, 1]   # P(Benign)

# ─────────────────────────────────────────────
# 6. Evaluation Metrics
# ─────────────────────────────────────────────
print("\n" + "-"*65)
print("  5. EVALUATION METRICS")
print("-"*65)

acc  = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec  = recall_score(y_test, y_pred)
f1   = f1_score(y_test, y_pred)
auc  = roc_auc_score(y_test, y_prob)

print(f"\n  Accuracy  : {acc:.4f}  ({acc*100:.2f}%)")
print(f"  Precision : {prec:.4f}")
print(f"  Recall    : {rec:.4f}")
print(f"  F1-Score  : {f1:.4f}")
print(f"  ROC-AUC   : {auc:.4f}")

print("\n[Classification Report]")
print(classification_report(y_test, y_pred, target_names=["Malignant", "Benign"]))

metrics_dict = {
    "accuracy":  round(acc,  4),
    "precision": round(prec, 4),
    "recall":    round(rec,  4),
    "f1_score":  round(f1,   4),
    "roc_auc":   round(auc,  4),
    "cv_mean":   round(cv_scores.mean(), 4),
    "cv_std":    round(cv_scores.std(),  4)
}
with open("evaluation_metrics.json", "w") as f:
    json.dump(metrics_dict, f, indent=4)
print("  [OK] Saved: evaluation_metrics.json")

# ── Plot 5: Confusion Matrix ───────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Confusion Matrix -- Logistic Regression", fontsize=16, fontweight="bold", color="#c0b0ff")

cm     = confusion_matrix(y_test, y_pred)
labels = ["Malignant", "Benign"]

disp1 = ConfusionMatrixDisplay(cm, display_labels=labels)
disp1.plot(ax=axes[0], colorbar=False, cmap="Purples")
axes[0].set_title("Counts")
axes[0].set_facecolor("#1a1a2e")

cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
disp2   = ConfusionMatrixDisplay(cm_norm, display_labels=labels)
disp2.plot(ax=axes[1], colorbar=False, cmap="Purples")
axes[1].set_title("Normalized (Row-wise)")
axes[1].set_facecolor("#1a1a2e")

for ax in axes:
    ax.set_facecolor("#1a1a2e")
    for text in ax.texts:
        text.set_color("#ffffff"); text.set_fontsize(13)

plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/05_confusion_matrix.png", bbox_inches="tight")
plt.close()
print(f"\n  Saved: {PLOTS_DIR}/05_confusion_matrix.png")

# ── Plot 6: ROC Curve ─────────────────────────
fpr, tpr, thresholds_roc = roc_curve(y_test, y_prob)
fig, ax = plt.subplots(figsize=(8, 7))
ax.plot(fpr, tpr, color="#7c3aed", lw=2.5, label=f"Logistic Regression (AUC = {auc:.4f})")
ax.plot([0, 1], [0, 1], color="#555577", lw=1.5, linestyle="--", label="Random Classifier")
ax.fill_between(fpr, tpr, alpha=0.12, color="#7c3aed")
ax.set_xlabel("False Positive Rate (1 - Specificity)")
ax.set_ylabel("True Positive Rate (Sensitivity / Recall)")
ax.set_title("ROC Curve", fontsize=16, fontweight="bold")
ax.legend(loc="lower right")
ax.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/06_roc_curve.png", bbox_inches="tight")
plt.close()
print(f"  Saved: {PLOTS_DIR}/06_roc_curve.png")

# ─────────────────────────────────────────────
# 7. Sigmoid Function Illustration
# ─────────────────────────────────────────────
print("\n" + "-"*65)
print("  6. SIGMOID FUNCTION")
print("-"*65)

z       = np.linspace(-10, 10, 500)
sigmoid = 1 / (1 + np.exp(-z))

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(z, sigmoid, color="#7c3aed", lw=3, label=r"$\sigma(z)=\frac{1}{1+e^{-z}}$")
ax.axhline(0.5, color="#06b6d4", lw=1.5, linestyle="--", label="Decision boundary (0.5)")
ax.axvline(0.0, color="#a0a0cc", lw=1, linestyle=":")
ax.fill_between(z, sigmoid, 0.5, where=(sigmoid > 0.5), alpha=0.12, color="#06b6d4", label="Predict Benign")
ax.fill_between(z, sigmoid, 0.5, where=(sigmoid < 0.5), alpha=0.12, color="#7c3aed", label="Predict Malignant")
ax.set_xlabel("Linear Score  z = w^T x + b")
ax.set_ylabel("Probability  sigma(z)")
ax.set_title("Sigmoid Function -- Converting Linear Output to Probability", fontsize=14, fontweight="bold")
ax.legend()
ax.grid(True, alpha=0.4)

ax.annotate("sigma(0)=0.5\n(threshold)", xy=(0, 0.5), xytext=(2, 0.35),
            arrowprops=dict(arrowstyle="->", color="#ffffff"), color="#ffffff", fontsize=9)
ax.annotate("z -> +inf, sigma -> 1", xy=(8, 0.98), xytext=(5, 0.85),
            arrowprops=dict(arrowstyle="->", color="#06b6d4"), color="#06b6d4", fontsize=9)
ax.annotate("z -> -inf, sigma -> 0", xy=(-8, 0.02), xytext=(-8, 0.15),
            arrowprops=dict(arrowstyle="->", color="#7c3aed"), color="#7c3aed", fontsize=9)

plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/07_sigmoid_function.png", bbox_inches="tight")
plt.close()
print(f"  Saved: {PLOTS_DIR}/07_sigmoid_function.png")

# ─────────────────────────────────────────────
# 8. Threshold Analysis
# ─────────────────────────────────────────────
print("\n" + "-"*65)
print("  7. THRESHOLD ANALYSIS")
print("-"*65)

thresholds   = np.arange(0.01, 1.00, 0.01)
prec_list, rec_list, f1_list, acc_list = [], [], [], []

for t in thresholds:
    y_pred_t = (y_prob >= t).astype(int)
    prec_list.append(precision_score(y_test, y_pred_t, zero_division=0))
    rec_list.append(recall_score(y_test, y_pred_t, zero_division=0))
    f1_list.append(f1_score(y_test, y_pred_t, zero_division=0))
    acc_list.append(accuracy_score(y_test, y_pred_t))

best_f1_idx = np.argmax(f1_list)
best_f1_t   = thresholds[best_f1_idx]
print(f"\n  Best F1 threshold  : {best_f1_t:.2f}  (F1={f1_list[best_f1_idx]:.4f})")
print(f"  Default threshold  : 0.50  (F1={f1_list[49]:.4f})")

fig, axes = plt.subplots(2, 1, figsize=(12, 10))
fig.suptitle("Threshold Analysis -- Precision / Recall / F1 / Accuracy",
             fontsize=15, fontweight="bold", color="#c0b0ff")

axes[0].plot(thresholds, prec_list, color="#f59e0b", lw=2, label="Precision")
axes[0].plot(thresholds, rec_list,  color="#06b6d4", lw=2, label="Recall")
axes[0].plot(thresholds, f1_list,   color="#7c3aed", lw=2.5, label="F1-Score")
axes[0].axvline(0.5,      color="#a0a0cc", lw=1.5, linestyle="--", label="Default (0.5)")
axes[0].axvline(best_f1_t, color="#10b981", lw=1.5, linestyle="--", label=f"Best F1 ({best_f1_t:.2f})")
axes[0].set_ylabel("Score"); axes[0].set_xlabel("Classification Threshold")
axes[0].legend(); axes[0].grid(True, alpha=0.4)

axes[1].plot(thresholds, acc_list, color="#f43f5e", lw=2, label="Accuracy")
axes[1].axvline(0.5,      color="#a0a0cc", lw=1.5, linestyle="--", label="Default (0.5)")
axes[1].axvline(best_f1_t, color="#10b981", lw=1.5, linestyle="--", label=f"Best F1 ({best_f1_t:.2f})")
axes[1].set_ylabel("Accuracy"); axes[1].set_xlabel("Classification Threshold")
axes[1].legend(); axes[1].grid(True, alpha=0.4)

plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/08_threshold_analysis.png", bbox_inches="tight")
plt.close()
print(f"  Saved: {PLOTS_DIR}/08_threshold_analysis.png")

# ─────────────────────────────────────────────
# 9. Predicted vs Actual Distribution
# ─────────────────────────────────────────────
print("\n" + "-"*65)
print("  8. ACTUAL vs PREDICTED DISTRIBUTION")
print("-"*65)

actual_counts    = pd.Series(y_test.values).map({0:"Malignant",1:"Benign"}).value_counts()
predicted_counts = pd.Series(y_pred).map({0:"Malignant",1:"Benign"}).value_counts()

comparison = pd.DataFrame({"Actual": actual_counts, "Predicted": predicted_counts}).fillna(0).astype(int)
print("\n", comparison.to_string())

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Actual vs Predicted Class Distribution", fontsize=15, fontweight="bold", color="#c0b0ff")

x     = np.arange(len(comparison.index))
width = 0.35
axes[0].bar(x - width/2, comparison["Actual"],    width, label="Actual",    color=PALETTE_MAIN[0], alpha=0.85)
axes[0].bar(x + width/2, comparison["Predicted"], width, label="Predicted", color=PALETTE_MAIN[1], alpha=0.85)
axes[0].set_xticks(x); axes[0].set_xticklabels(comparison.index)
axes[0].set_title("Side-by-Side Count"); axes[0].set_ylabel("Count"); axes[0].legend()

axes[1].hist(y_prob[y_test.values==0], bins=25, alpha=0.65, color=PALETTE_MAIN[0], label="Malignant")
axes[1].hist(y_prob[y_test.values==1], bins=25, alpha=0.65, color=PALETTE_MAIN[1], label="Benign")
axes[1].axvline(0.5, color="#ffffff", lw=1.5, linestyle="--", label="Threshold 0.5")
axes[1].set_title("Predicted Probability Distribution")
axes[1].set_xlabel("P(Benign)"); axes[1].set_ylabel("Count"); axes[1].legend()

plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/09_actual_vs_predicted.png", bbox_inches="tight")
plt.close()
print(f"  Saved: {PLOTS_DIR}/09_actual_vs_predicted.png")

# ─────────────────────────────────────────────
# 10. Feature Importance (Coefficients)
# ─────────────────────────────────────────────
print("\n" + "-"*65)
print("  9. FEATURE IMPORTANCE -- MODEL COEFFICIENTS")
print("-"*65)

coef_df = pd.DataFrame({
    "Feature":     list(raw.feature_names),
    "Coefficient": model.coef_[0],
    "Abs_Coeff":   np.abs(model.coef_[0])
}).sort_values("Abs_Coeff", ascending=False)

print("\n[Top 10 Most Influential Features]")
print(coef_df.head(10).to_string(index=False))

coef_df.to_csv("feature_importance.csv", index=False)
print("\n  [OK] Saved: feature_importance.csv")

fig, ax = plt.subplots(figsize=(12, 9))
colors_bar = ["#7c3aed" if c < 0 else "#06b6d4" for c in coef_df["Coefficient"]]
ax.barh(coef_df["Feature"], coef_df["Coefficient"], color=colors_bar, edgecolor="none", alpha=0.85)
ax.axvline(0, color="#ffffff", lw=1.2, linestyle="--")
ax.set_xlabel("Logistic Regression Coefficient")
ax.set_title("Feature Importance -- Model Coefficients\n(Positive -> Benign | Negative -> Malignant)",
             fontsize=14, fontweight="bold")
ax.invert_yaxis()
legend_elements = [Patch(facecolor="#06b6d4", label="Positive -> Favors Benign"),
                   Patch(facecolor="#7c3aed", label="Negative -> Favors Malignant")]
ax.legend(handles=legend_elements, loc="lower right")
ax.grid(True, axis="x", alpha=0.4)
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/10_feature_importance.png", bbox_inches="tight")
plt.close()
print(f"  Saved: {PLOTS_DIR}/10_feature_importance.png")

# ─────────────────────────────────────────────
# 11. Summary Dashboard
# ─────────────────────────────────────────────
fig = plt.figure(figsize=(16, 10))
fig.patch.set_facecolor("#0f0f1a")
fig.suptitle("Model Performance Dashboard -- Logistic Regression\nBreast Cancer Wisconsin Dataset",
             fontsize=18, fontweight="bold", color="#c0b0ff", y=0.98)

gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.4)

# Metric cards (top row)
metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
metric_values = [acc, prec, rec, f1, auc]
metric_colors = ["#10b981", "#7c3aed", "#06b6d4", "#f59e0b", "#f43f5e"]

ax_metrics = fig.add_subplot(gs[0, :])
ax_metrics.set_facecolor("#1a1a2e")
ax_metrics.axis("off")
for i, (label, value, color) in enumerate(zip(metric_labels, metric_values, metric_colors)):
    x_pos = 0.08 + i * 0.19
    ax_metrics.add_patch(plt.Rectangle((x_pos - 0.07, 0.05), 0.16, 0.9,
                                        facecolor=color, alpha=0.15,
                                        transform=ax_metrics.transAxes))
    ax_metrics.text(x_pos, 0.60, f"{value:.4f}", ha="center", va="center",
                    fontsize=22, fontweight="bold", color=color,
                    transform=ax_metrics.transAxes)
    ax_metrics.text(x_pos, 0.25, label, ha="center", va="center",
                    fontsize=11, color="#a0a0cc",
                    transform=ax_metrics.transAxes)

# ROC Curve
ax_roc = fig.add_subplot(gs[1, 0])
ax_roc.set_facecolor("#1a1a2e")
ax_roc.plot(fpr, tpr, color="#7c3aed", lw=2.5, label=f"AUC={auc:.3f}")
ax_roc.plot([0,1],[0,1], color="#555577", lw=1.5, linestyle="--")
ax_roc.fill_between(fpr, tpr, alpha=0.12, color="#7c3aed")
ax_roc.set_xlabel("FPR"); ax_roc.set_ylabel("TPR")
ax_roc.set_title("ROC Curve"); ax_roc.legend(fontsize=9); ax_roc.grid(True, alpha=0.3)

# Confusion Matrix
ax_cm = fig.add_subplot(gs[1, 1])
ax_cm.set_facecolor("#1a1a2e")
sns.heatmap(cm, annot=True, fmt="d", cmap="Purples", ax=ax_cm,
            xticklabels=["Malignant","Benign"], yticklabels=["Malignant","Benign"],
            cbar=False, linewidths=1.5, linecolor="#0f0f1a",
            annot_kws={"size": 16, "weight": "bold", "color": "white"})
ax_cm.set_title("Confusion Matrix")
ax_cm.set_xlabel("Predicted"); ax_cm.set_ylabel("Actual")

# Feature Importance (Top 10)
ax_fi = fig.add_subplot(gs[1, 2])
ax_fi.set_facecolor("#1a1a2e")
top10 = coef_df.head(10)
colors_top = ["#7c3aed" if c < 0 else "#06b6d4" for c in top10["Coefficient"]]
ax_fi.barh(top10["Feature"], top10["Coefficient"], color=colors_top, alpha=0.85)
ax_fi.axvline(0, color="#ffffff", lw=1, linestyle="--")
ax_fi.set_title("Top 10 Coefficients"); ax_fi.invert_yaxis()
ax_fi.tick_params(axis="y", labelsize=7)
ax_fi.grid(True, axis="x", alpha=0.3)

plt.savefig(f"{PLOTS_DIR}/11_summary_dashboard.png", bbox_inches="tight", facecolor="#0f0f1a")
plt.close()
print(f"\n  Saved: {PLOTS_DIR}/11_summary_dashboard.png")

# ─────────────────────────────────────────────
# 12. Final Summary
# ─────────────────────────────────────────────
print("\n" + "="*65)
print("  FINAL SUMMARY")
print("="*65)
print(f"""
  Dataset        : Breast Cancer Wisconsin (569 samples, 30 features)
  Train / Test   : {X_train.shape[0]} / {X_test.shape[0]} (80/20 stratified split)
  Preprocessing  : StandardScaler (no missing values in dataset)

  +-----------------------------+-----------+
  |  Metric                     |  Score    |
  +-----------------------------+-----------+
  |  Accuracy                   |  {acc:.4f}  |
  |  Precision                  |  {prec:.4f}  |
  |  Recall                     |  {rec:.4f}  |
  |  F1-Score                   |  {f1:.4f}  |
  |  ROC-AUC                    |  {auc:.4f}  |
  |  CV Accuracy (5-Fold)       |  {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}  |
  +-----------------------------+-----------+

  Confusion Matrix:
    TP={cm[1,1]}  FN={cm[1,0]}
    FP={cm[0,1]}  TN={cm[0,0]}

  Best F1 Threshold : {best_f1_t:.2f}
  Default Threshold : 0.50

  All plots saved in  -> {PLOTS_DIR}/
  Metrics saved       -> evaluation_metrics.json
  Coefficients saved  -> feature_importance.csv
""")
print("="*65 + "\n")
