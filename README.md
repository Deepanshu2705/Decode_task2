# 💳 Supervised Learning: Fraud Detection Pipeline

A complete, end-to-end **Machine Learning pipeline** for detecting fraudulent financial transactions in highly imbalanced datasets. Developed as an industrial training project for **DecodeLabs**, this implementation follows industry best practices by eliminating data leakage, handling class imbalance correctly, and optimizing model performance through exhaustive hyperparameter tuning.

The project compares two widely used supervised learning algorithms:

- **Logistic Regression** (Parametric Baseline)
- **Random Forest Classifier** (Non-Parametric Ensemble)

---

# 📑 Table of Contents

- Project Overview
- Pipeline Architecture
- Dataset Information
- Feature Engineering
- Model Training
- Hyperparameter Optimization
- Performance Evaluation
- Installation
- Project Structure
- Execution Flow
- Technologies Used

---

# 📌 Project Overview

Fraud detection is a highly imbalanced classification problem where fraudulent transactions account for less than **0.2%** of all observations.

Instead of maximizing traditional **accuracy**, this project focuses on metrics that truly matter for fraud detection:

- Precision
- Recall
- F1-Score
- ROC-AUC

The pipeline is designed to:

- Prevent data leakage
- Handle extreme class imbalance
- Compare linear and ensemble learning methods
- Optimize model performance using GridSearchCV
- Produce production-ready evaluation results

---

# 🏗 Pipeline Architecture

```text
Raw Credit Card Dataset
          │
          ▼
┌──────────────────────────┐
│ Data Preprocessing       │
├──────────────────────────┤
│ • Robust Scaling         │
│ • Stratified Train/Test  │
└──────────────────────────┘
          │
          ▼
┌──────────────────────────┐
│ Imbalanced Pipeline      │
├──────────────────────────┤
│ • SMOTE                 │
│ • Classifier            │
└──────────────────────────┘
          │
          ▼
┌──────────────────────────┐
│ Hyperparameter Tuning    │
├──────────────────────────┤
│ • GridSearchCV          │
│ • Cross Validation      │
└──────────────────────────┘
          │
          ▼
┌──────────────────────────┐
│ Model Evaluation         │
├──────────────────────────┤
│ • ROC-AUC               │
│ • Precision             │
│ • Recall                │
│ • F1 Score              │
└──────────────────────────┘
```

---

# ⚙ Pipeline Components

## 1. Feature Scaling

Financial transaction values often contain extreme outliers.

To preserve meaningful patterns while reducing the influence of large values, the pipeline applies:

```python
RobustScaler()
```

Scaled Features:

- `Amount`
- `Time`

---

## 2. Stratified Train-Test Split

The dataset is divided into:

- **80% Training**
- **20% Testing**

using

```python
train_test_split(..., stratify=y)
```

This ensures both datasets preserve the original fraud distribution.

---

## 3. Handling Class Imbalance

Fraudulent transactions represent only **0.17%** of the dataset.

To overcome this imbalance, the pipeline applies:

```python
SMOTE()
```

Synthetic Minority Over-sampling Technique (SMOTE) generates synthetic fraud samples **only on the training data**, preventing information leakage into the test set.

---

## 4. Leak-Free Machine Learning Pipeline

The complete workflow is built using

```python
imblearn.pipeline.Pipeline
```

Pipeline Structure:

```text
SMOTE
   ↓
Classifier
```

This guarantees:

- No data leakage
- Reproducible preprocessing
- Production-ready workflow

---

# 📊 Dataset Information

The project uses the **Kaggle Credit Card Fraud Detection Dataset**, originally collected by the **Machine Learning Group at Université Libre de Bruxelles**.

| Attribute | Value |
|-----------|------:|
| Total Transactions | 284,807 |
| Legitimate Transactions | 284,315 (99.83%) |
| Fraudulent Transactions | 492 (0.17%) |
| Total Features | 31 |
| PCA Features | V1 – V28 |
| Additional Features | Time, Amount, Class |

---

# 🤖 Models Implemented

## Logistic Regression

A linear probabilistic classifier serving as the project baseline.

Characteristics:

- Fast training
- Highly interpretable
- Performs well with scaled features
- Good recall on minority classes

---

## Random Forest Classifier

An ensemble learning algorithm that combines multiple decision trees.

Advantages:

- Handles nonlinear relationships
- Resistant to overfitting
- Strong performance on imbalanced datasets
- Captures complex feature interactions

---

# 🔍 Hyperparameter Optimization

The Random Forest model is optimized using:

```python
GridSearchCV()
```

Configuration:

- 3-Fold Cross Validation
- ROC-AUC optimization
- Parallel processing (`n_jobs=-1`)

### Best Hyperparameters

| Parameter | Value |
|-----------|------:|
| max_depth | 10 |
| min_samples_split | 2 |
| n_estimators | 50 |

---

# 📈 Model Performance

## Logistic Regression

Default threshold (0.5):

- Recall: **92%**
- Precision: **5%**

After increasing the decision threshold to **90% probability**:

- Precision improved to **20%**
- Recall decreased slightly

---

## Random Forest

Default model performance:

- Precision: **85%**
- Recall: **86%**

---

## Optimized Random Forest

| Metric | Score |
|---------|-------|
| Cross Validation ROC-AUC | **0.9823** |
| Hold-out Test ROC-AUC | **0.9855** |

The final ROC-AUC exceeds the project target of **0.85**, demonstrating excellent separability between fraudulent and legitimate transactions.

---

## Final Classification Report

```text
              precision    recall    f1-score    support

Class 0          1.00       1.00       1.00       56864
Class 1          0.39       0.86       0.53          98

Accuracy                               1.00       56962
```

> **Note:** Although precision decreases to **39%** at the default threshold, the model achieves an outstanding **ROC-AUC of 0.9855**, allowing organizations to adjust the decision threshold according to business requirements.

---

# 💻 Installation

Install all required dependencies before running the notebook.

```bash
pip install pandas numpy scikit-learn imbalanced-learn matplotlib
```

---

# 📂 Project Structure

```text
Fraud-Detection-Pipeline/
│
├── creditcard.csv
├── fraud_detection.ipynb
├── README.md
└── requirements.txt
```

---

# ▶ Execution Flow

## Step 1

Load the dataset.

```python
df = pd.read_csv("creditcard.csv")
```

---

## Step 2

Apply Robust Scaling.

- Scale `Amount`
- Scale `Time`

---

## Step 3

Create a stratified train-test split.

---

## Step 4

Build the Machine Learning pipelines.

```python
Logistic Regression Pipeline
SMOTE
    ↓
Logistic Regression
```

```python
Random Forest Pipeline
SMOTE
    ↓
Random Forest Classifier
```

---

## Step 5

Train both models.

---

## Step 6

Optimize the Random Forest model using GridSearchCV.

---

## Step 7

Evaluate using:

- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix

---

# 🛠 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Imbalanced-learn
- Matplotlib
- Jupyter Notebook

---

# ⭐ Key Features

- End-to-End Fraud Detection Pipeline
- Leak-Free Machine Learning Workflow
- RobustScaler Preprocessing
- Stratified Data Splitting
- SMOTE-Based Class Balancing
- Logistic Regression Baseline
- Random Forest Classifier
- Hyperparameter Optimization
- GridSearchCV
- Cross Validation
- ROC-AUC Evaluation
- Production-Ready Pipeline
- Imbalanced Dataset Handling

---

# 📌 Final Outcome

This project demonstrates how to build an **industry-grade fraud detection pipeline** capable of handling severe class imbalance while maintaining high predictive performance.

The final workflow is:

- Data Leakage Safe
- Highly Modular
- Fully Reproducible
- Hyperparameter Optimized
- Enterprise Ready
- Suitable for Production Deployment
