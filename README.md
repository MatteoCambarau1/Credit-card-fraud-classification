# Credit Card Fraud Detection - Classification Analysis in R

## Description

This project applies and compares multiple classification models to detect **fraudulent credit card transactions**, using the `creditcard.csv` dataset. Given the strong class imbalance (very few fraud cases vs. normal transactions), the analysis evaluates each model not only on accuracy but also through **ROC curves and AUC**, which are more informative metrics in imbalanced classification problems.

## Project Structure

```
├── Fraud_transaction_Classificazione.R    # Main analysis script
├── creditcard.csv                          # Dataset (to be added manually)
└── README.md
```

## Dataset

The expected input file is `creditcard.csv`, commonly available on [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

**Target variable:** `Class`
- `0` → `"Normale"` — legitimate transaction
- `1` → `"Fraud"` — fraudulent transaction

The dataset contains anonymized PCA-derived features (`V1`–`V28`), plus `Amount` and `Time`. The `Time` column is removed during pre-processing as it is not informative for classification.

## Requirements

```r
install.packages(c("ggplot2", "aplore3", "MASS", "caret", "e1071", "pROC"))
```

## Pre-processing

- Target variable `Class` converted to factor with labels `"Normale"` / `"Fraud"`
- `Time` column removed
- Missing value check via `colSums(is.na())`
- For QDA: factor predictors converted to numeric via a `for` loop (required to compute covariance matrices)

## Workflow

### 1. Exploratory Analysis
- Bar chart of class distribution (`Class`) to visualize imbalance
- Density plot of `Amount` by class to assess discriminant power

### 2. Train / Test Split
**75% training (`c.app`) / 25% test (`c.test`)** — `set.seed(123)`

---

### 3. Models

#### Logistic Regression
- Null model (`Class ~ 1`) and full model (`Class ~ .`) fitted
- Best predictors selected via **bidirectional stepAIC**:

```
Class ~ V14 + V10 + V4 + V16 + V8 + V5 + V21 + V22 +
        V13 + V23 + V27 + V20 + V9 + V28 + V12 + V1
```

- Predictions on test set with threshold 0.5
- Confusion matrix and misclassification rate computed
- **10-fold Cross-Validation** via `caret`

#### LDA — Linear Discriminant Analysis
- Trained on all predictors
- Posterior probabilities and LDA histogram inspected
- Confusion matrix on test set
- **10-fold Cross-Validation** via `caret`

#### QDA — Quadratic Discriminant Analysis
- Factor predictors converted to numeric before fitting
- Trained using `qda(c.app[,-30], grouping = c.app$Class)`
- Predictions on numeric version of test set
- **10-fold Cross-Validation** on numerically preprocessed training set

#### Naive Bayes
- Fitted via `e1071::naiveBayes()`
- Outputs prior probabilities and class-conditional distributions
- Predictions and misclassification error on test set

---

### 4. Model Comparison — ROC Curves & AUC

All four models are compared using **ROC curves** (via `pROC`), plotting sensitivity vs. 1-specificity. AUC is computed for each model:

| Model | Color on ROC plot |
|-------|-------------------|
| Logistic Regression | Blue |
| LDA | Green |
| QDA | Purple |
| Naive Bayes | Orange |

```r
# AUC printed at runtime for each model:
cat("AUC LOG:", auc(roc_curve.log))
cat("AUC LDA:", auc(roc_curve.lda))
cat("AUC QDA:", auc(roc_curve.qda))
cat("AUC NB:",  auc(roc_curve.nb))
```

> In fraud detection, **AUC is more meaningful than accuracy** due to the strong class imbalance. A model with high accuracy could still fail to detect most fraud cases.

---

## How to Run

1. Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it in the working directory.
2. Open `Fraud_transaction_Classificazione.R` in RStudio.
3. Run the script sequentially — all required packages are installed within the script.

## Author

Project developed as a comparative exercise in classification methods applied to fraud detection, with emphasis on ROC/AUC evaluation for imbalanced datasets.
