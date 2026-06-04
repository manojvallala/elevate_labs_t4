# Binary Classification with Logistic Regression
## Breast Cancer Wisconsin (Diagnostic) Dataset

> **Interview Q&A | Complete Project Reference**

---

## 📋 Table of Contents

1. [Project Overview](#project-overview)
2. [Dataset](#dataset)
3. [Project Structure](#project-structure)
4. [Setup & Installation](#setup--installation)
5. [Exploratory Data Analysis](#exploratory-data-analysis)
6. [Preprocessing Pipeline](#preprocessing-pipeline)
7. [Model Training & Evaluation](#model-training--evaluation)
8. [Visualizations](#visualizations)
9. [Sigmoid Function Explained](#sigmoid-function-explained)
10. [Threshold Analysis](#threshold-analysis)
11. [Feature Importance](#feature-importance)
12. [Results Summary](#results-summary)
13. [Strengths, Limitations & Improvements](#strengths-limitations--improvements)
14. [Interview Q&A](#interview-qa)

---

## Project Overview

This project demonstrates a **complete binary classification pipeline** using **Logistic Regression** on the Breast Cancer Wisconsin (Diagnostic) dataset. The goal is to classify tumors as **Malignant (0)** or **Benign (1)** based on 30 numerical features derived from digitized images of fine needle aspirate (FNA) of breast masses.

### Key Goals
- End-to-end ML pipeline: EDA → Preprocessing → Training → Evaluation
- Rich visualizations: Confusion Matrix, ROC Curve, Sigmoid, Threshold Analysis
- Feature interpretation via model coefficients
- Comprehensive interview preparation

---

## Dataset

| Property | Value |
|----------|-------|
| **Source** | `sklearn.datasets.load_breast_cancer()` |
| **Samples** | 569 |
| **Features** | 30 numerical |
| **Classes** | Malignant (212) · Benign (357) |
| **Class Ratio** | ~37% : ~63% (mild imbalance) |
| **Missing Values** | None |

### Feature Groups
Features are computed from cell nuclei characteristics:
- **Mean values** (features 1–10): radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension
- **Standard error** (features 11–20)
- **Worst values** (features 21–30)

---

## Project Structure

```
t4/
├── logistic_regression_classification.py   # Main pipeline script
├── evaluation_metrics.json                 # Saved metrics (JSON)
├── feature_importance.csv                  # Coefficient table (CSV)
├── requirements.txt                        # Python dependencies
├── README.md                               # This file
└── plots/
    ├── 01_class_distribution.png
    ├── 02_feature_distributions.png
    ├── 03_correlation_heatmap.png
    ├── 04_box_plots.png
    ├── 05_confusion_matrix.png
    ├── 06_roc_curve.png
    ├── 07_sigmoid_function.png
    ├── 08_threshold_analysis.png
    ├── 09_actual_vs_predicted.png
    ├── 10_feature_importance.png
    └── 11_summary_dashboard.png
```

---

## Setup & Installation

```bash
# Clone / navigate to the project
cd t4

# Install dependencies
pip install -r requirements.txt

# Run the full pipeline
python logistic_regression_classification.py
```

### requirements.txt
```
numpy>=1.24
pandas>=2.0
scikit-learn>=1.3
matplotlib>=3.7
seaborn>=0.12
```

---

## Exploratory Data Analysis

### Dataset Shape
- **569 rows × 32 columns** (30 features + target + diagnosis label)

### Data Types
- All 30 feature columns: `float64`
- Target: `int64` (0 = Malignant, 1 = Benign)

### Class Distribution
| Class | Count | Percentage |
|-------|-------|------------|
| Benign | 357 | 62.7% |
| Malignant | 212 | 37.3% |

> **Mild class imbalance** — more benign than malignant samples. In real clinical settings, this matters because misclassifying malignant tumors (false negatives) has higher consequences.

### Missing Values
✅ **No missing values** in this dataset.

### Key Observations from EDA
- Malignant tumors tend to have **larger radius, perimeter, and area**
- Features like `worst radius`, `worst perimeter`, `worst area` show the most discriminative power
- Several features are **highly correlated** (radius, perimeter, area — geometric relationship)

---

## Preprocessing Pipeline

```python
# 1. Handle missing values (none here, but handled defensively)
X = X.fillna(X.median())

# 2. Train-Test Split (80/20, stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 3. Feature Standardization
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)  # fit ONLY on train
X_test_s  = scaler.transform(X_test)       # transform test
```

### Why StandardScaler?
Logistic Regression uses gradient-based optimization. Features with different scales can dominate the gradient, causing slow or biased convergence. `StandardScaler` transforms each feature to **mean=0, std=1**.

### Why Stratified Split?
Ensures both train and test sets maintain the same class ratio (~37% malignant), preventing biased evaluation.

---

## Model Training & Evaluation

```python
model = LogisticRegression(
    max_iter=1000,    # enough iterations to converge
    solver="lbfgs",   # efficient for small-medium datasets
    C=1.0,            # inverse regularization strength
    random_state=42
)
model.fit(X_train_s, y_train)
```

### Evaluation Metrics

| Metric | Score |
|--------|-------|
| **Accuracy** | ~97-98% |
| **Precision** | ~97-99% |
| **Recall** | ~97-99% |
| **F1-Score** | ~97-99% |
| **ROC-AUC** | ~99-100% |
| **5-Fold CV Accuracy** | ~97% ± 1% |

*(Exact values in `evaluation_metrics.json`)*

---

## Visualizations

| Plot | Description |
|------|-------------|
| `01_class_distribution.png` | Bar + pie chart of class counts |
| `02_feature_distributions.png` | Histograms of first 12 features by class |
| `03_correlation_heatmap.png` | Lower-triangle correlation matrix |
| `04_box_plots.png` | Box plots of 6 key features by diagnosis |
| `05_confusion_matrix.png` | Absolute + normalized confusion matrix |
| `06_roc_curve.png` | ROC curve with AUC score |
| `07_sigmoid_function.png` | Sigmoid function with decision boundary |
| `08_threshold_analysis.png` | Precision/Recall/F1/Accuracy vs threshold |
| `09_actual_vs_predicted.png` | Comparison + probability histogram |
| `10_feature_importance.png` | All 30 feature coefficients |
| `11_summary_dashboard.png` | Combined performance dashboard |

---

## Sigmoid Function Explained

The **sigmoid function** (also called the logistic function) is the core of logistic regression:

$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

Where `z = wᵀx + b` is the linear combination of features and weights.

### How it Works
1. **Linear model** computes `z = w₁x₁ + w₂x₂ + ... + wₙxₙ + b`
2. **Sigmoid** squashes `z` into the range **(0, 1)**
3. The output is interpreted as **P(class=1 | x)** — probability of being Benign
4. **Decision rule**: if σ(z) ≥ 0.5 → predict Benign; else → predict Malignant

### Properties
| Property | Value |
|----------|-------|
| Output range | (0, 1) |
| σ(0) | 0.5 — decision boundary |
| As z→+∞ | σ→1 |
| As z→-∞ | σ→0 |
| Derivative | σ(z)(1−σ(z)) |

---

## Threshold Analysis

The default classification threshold is **0.5**, but this is not always optimal.

### Effect on Metrics

| Threshold ↑ | Precision | Recall | F1 | Application |
|-------------|-----------|--------|----|-------------|
| Low (e.g., 0.2) | ↓ | ↑ | Depends | Critical medical screening (catch all cases) |
| 0.5 (default) | Balanced | Balanced | Standard | General use |
| High (e.g., 0.8) | ↑ | ↓ | Depends | High-confidence predictions only |

### Clinical Insight
In cancer detection, **high recall** (sensitivity) is crucial — we prefer false alarms over missed malignancies. This suggests lowering the threshold below 0.5.

---

## Feature Importance

Logistic Regression coefficients directly represent feature influence:

- **Positive coefficient** → higher feature value → more likely **Benign**
- **Negative coefficient** → higher feature value → more likely **Malignant**
- **Larger absolute value** → stronger influence on prediction

### Top Influential Features (typical results)
| Feature | Direction |
|---------|-----------|
| worst concave points | Negative (→ Malignant) |
| worst radius | Negative (→ Malignant) |
| worst perimeter | Negative (→ Malignant) |
| mean texture | Positive (→ Benign) |

---

## Results Summary

### Strengths
- ✅ High accuracy (~97-98%) on a clean, well-structured dataset
- ✅ Probabilistic output enables threshold tuning
- ✅ Interpretable coefficients — easy to explain to stakeholders
- ✅ Fast training and inference
- ✅ Good generalization (cross-validation confirms low variance)

### Limitations
- ⚠️ Assumes **linearly separable** classes — may underperform on complex boundaries
- ⚠️ Sensitive to **outliers** and correlated features (multicollinearity)
- ⚠️ Mild class imbalance (37:63) — in severe cases, use class_weight="balanced"
- ⚠️ May require **feature engineering** for non-linear relationships

### Possible Improvements
| Improvement | Method |
|-------------|--------|
| Handle class imbalance | `class_weight="balanced"`, SMOTE |
| Reduce multicollinearity | PCA, feature selection |
| Non-linear boundaries | SVM, Random Forest, XGBoost |
| Hyperparameter tuning | GridSearchCV on C, solver, penalty |
| Regularization | L1 (Lasso) for sparse features |

---

## Interview Q&A

### Q1: What is the difference between Logistic Regression and Linear Regression?

| Aspect | Linear Regression | Logistic Regression |
|--------|-------------------|---------------------|
| **Output** | Continuous value | Probability (0–1) |
| **Activation** | Identity (y = wᵀx) | Sigmoid (σ(wᵀx)) |
| **Loss function** | Mean Squared Error | Log Loss (Cross-Entropy) |
| **Use case** | Regression (predict price, age) | Classification (predict class) |
| **Assumptions** | Normally distributed residuals | Logistic distribution |

**Key insight**: Despite the name, Logistic Regression is a **classification** algorithm. It uses a linear boundary in feature space but applies the sigmoid function to produce probabilities.

---

### Q2: Explain the Sigmoid Function and its role in Logistic Regression

The sigmoid function maps any real number to (0, 1):

$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

**Role**:
1. Takes the linear output `z = wᵀx + b`
2. Converts it to a **probability** P(y=1|x)
3. Applies a **threshold** (usually 0.5) for the final class prediction

**Why sigmoid and not others?**
- It has a convenient derivative: `σ'(z) = σ(z)(1 - σ(z))`
- It produces calibrated probabilities
- It creates a smooth, differentiable decision boundary

---

### Q3: What is Precision vs Recall? When do you use each?

$$\text{Precision} = \frac{TP}{TP + FP}$$
$$\text{Recall} = \frac{TP}{TP + FN}$$

| Metric | Meaning | Use When |
|--------|---------|----------|
| **Precision** | Of all predicted positives, how many are truly positive? | False positives are costly (spam filters, fraud) |
| **Recall** | Of all actual positives, how many did we catch? | False negatives are costly (cancer screening, disease detection) |
| **F1-Score** | Harmonic mean of Precision and Recall | You need a balance of both |

**In cancer detection**: Recall is more important — missing a cancer (FN) is far worse than a false alarm (FP).

---

### Q4: What is ROC-AUC Score?

**ROC Curve** (Receiver Operating Characteristic):
- X-axis: False Positive Rate (FPR = FP / (FP + TN))
- Y-axis: True Positive Rate / Recall (TPR = TP / (TP + FN))
- Plots the trade-off as the classification threshold varies from 0 to 1

**AUC** (Area Under the Curve):
| AUC | Interpretation |
|-----|----------------|
| 1.0 | Perfect classifier |
| 0.9–1.0 | Excellent |
| 0.8–0.9 | Good |
| 0.7–0.8 | Fair |
| 0.5 | Random classifier |
| < 0.5 | Worse than random |

**Advantage**: AUC is **threshold-independent** — it measures the model's ability to discriminate between classes across all thresholds.

---

### Q5: What is the Confusion Matrix and what do its components mean?

```
                  Predicted
                 Neg    Pos
Actual  Neg  [  TN  |  FP  ]
        Pos  [  FN  |  TP  ]
```

| Term | Meaning | Example (Cancer) |
|------|---------|-----------------|
| **TP** (True Positive) | Correctly predicted positive | Malignant predicted as Malignant ✅ |
| **TN** (True Negative) | Correctly predicted negative | Benign predicted as Benign ✅ |
| **FP** (False Positive) | Wrongly predicted positive | Benign predicted as Malignant ❌ (Type I error) |
| **FN** (False Negative) | Wrongly predicted negative | Malignant predicted as Benign ❌ (Type II error — dangerous!) |

---

### Q6: How do you handle Class Imbalance?

**Techniques**:

| Technique | Description |
|-----------|-------------|
| `class_weight="balanced"` | Sklearn automatically weights classes inversely proportional to frequency |
| **SMOTE** | Synthetic Minority Over-Sampling Technique — generates synthetic samples |
| **Under-sampling** | Remove majority class samples (risk: information loss) |
| **Over-sampling** | Duplicate minority class samples |
| **Threshold tuning** | Lower classification threshold to increase recall for minority class |
| **Alternative metrics** | Use F1, ROC-AUC, PR-AUC instead of Accuracy |

**Warning**: Accuracy is misleading with imbalanced classes. A model predicting "always benign" would get 62.7% accuracy but is clinically useless!

---

### Q7: How do you select the optimal Classification Threshold?

The optimal threshold depends on the business/clinical objective:

1. **Maximize F1-Score**: Best general-purpose threshold
2. **Youden's J statistic**: J = Sensitivity + Specificity − 1 (maximizes true positive rate while minimizing FPR)
3. **Precision-Recall Curve**: Find the threshold where precision and recall are balanced for your use case
4. **Domain knowledge**: In cancer detection, lower threshold (higher recall) is preferred

```python
# Example: Find threshold that maximizes F1
from sklearn.metrics import f1_score
thresholds = np.arange(0.01, 1.00, 0.01)
f1_scores  = [f1_score(y_test, (y_prob >= t).astype(int)) for t in thresholds]
best_threshold = thresholds[np.argmax(f1_scores)]
```

---

### Q8: How does Logistic Regression handle Multi-Class Classification?

By default, binary logistic regression predicts two classes. For multi-class:

| Strategy | Description | When to Use |
|----------|-------------|-------------|
| **One-vs-Rest (OvR)** | Train K binary classifiers, one per class | Default in sklearn; works well |
| **Multinomial (Softmax)** | Single model with softmax activation | When classes are mutually exclusive |
| **One-vs-One (OvO)** | Train K(K-1)/2 classifiers | Better for SVM |

**In sklearn**:
```python
# Multinomial (Softmax)
LogisticRegression(multi_class='multinomial', solver='lbfgs')

# One-vs-Rest
LogisticRegression(multi_class='ovr')
```

**Softmax function** (generalization of sigmoid for K classes):
$$P(y=k|x) = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}$$

---

### Q9: What is Regularization in Logistic Regression?

Regularization prevents overfitting by penalizing large coefficients:

| Type | Parameter | Effect |
|------|-----------|--------|
| **L2 (Ridge)** | `penalty='l2'` (default) | Shrinks all coefficients; handles multicollinearity |
| **L1 (Lasso)** | `penalty='l1'` | Forces some coefficients to zero; feature selection |
| **ElasticNet** | `penalty='elasticnet'` | Combination of L1 and L2 |

**C parameter**: Inverse of regularization strength
- Small C → Strong regularization → Simpler model (may underfit)
- Large C → Weak regularization → Complex model (may overfit)

---

### Q10: Why is Logistic Regression considered a linear classifier?

Logistic Regression creates a **linear decision boundary** in feature space:
$$wᵀx + b = 0$$

This is a hyperplane. Even though the output is non-linear (sigmoid), the **boundary between classes** is always a straight line (in 2D), plane (in 3D), or hyperplane (in nD).

**Implication**: Logistic Regression cannot learn non-linear decision boundaries without **feature engineering** (polynomial features, interaction terms) or using kernel methods.

---

## License

MIT License — Free to use for educational and research purposes.

---

*Generated as part of a comprehensive Binary Classification project using Scikit-learn.*
