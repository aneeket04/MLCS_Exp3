MLCS_Exp3
=========================================

MLCS LAB

Title: Defining a Machine Learning Problem for ATM Fraud Detection Systems.

Type: Read-Only Documentation Code (For GitHub Repository)

Somaiya Vidyavihar University  
KJSSE/AI&DS/TYBTECH /SEM-VI/MLCS/2025-26

-----------------------------------------

## Methodology – Steps in Defining a Problem in ML/AI

### 1. Understand the Problem Domain

The domain of financial cybersecurity (fintech security) focuses on identifying, analyzing, and mitigating fraud in digital and physical banking systems. ATM fraud is a critical threat area because it directly impacts customers, banks, and merchants through unauthorized cash withdrawals and account compromise.

**Example context (ATM fraud):**
- Attackers may use stolen/skimming-captured card data, PIN compromise, card trapping, or social-engineering to perform **unauthorized ATM withdrawals**.
- Fraud patterns evolve quickly (new skimming techniques, mule networks, regional campaigns), so purely rule-based detection can become outdated.

### 2. Articulate the Problem Statement

**Problem Statement:**
“Develop a machine learning model that classifies ATM transactions as fraud or legitimate with at least 90% accuracy (and high recall on fraud), enabling near real-time alerts and automated risk controls to reduce financial loss and customer impact.”

This statement:
- **Defines the task**: binary classification (fraud vs legitimate)
- **Outlines success criteria**: ≥90% accuracy (and strong fraud detection performance)
- **Links to business goals**: fraud prevention, risk automation, cost reduction, customer trust

### 3. Identify Input Data Requirements

**Data needed (typical features):**
- **Transaction details**: amount, timestamp, transaction type, currency
- **ATM/terminal metadata**: ATM ID, location (city/region), terminal risk score, bank/merchant codes
- **Card/account behavior**: average spend/withdrawal, recent velocity (count in last X minutes/hours), time since last transaction
- **Geo-behavior signals**: distance from last known location, improbable travel indicators
- **Authentication signals**: PIN retry count, fallback modes, chip/magstripe usage (if available)
- **Historical labels**: confirmed fraud cases and chargeback outcomes

**Format:** CSV or JSON  
**Source (examples):** bank transaction logs, synthetic datasets, or public fraud datasets (where available)  
**Bias & privacy considerations:**
- Ensure representation across regions, ATM types, and customer segments
- Protect PII (mask card numbers, encrypt identifiers, comply with privacy regulations)
- Avoid leakage (features that directly encode the label outcome, e.g., “chargeback_flag” at prediction time)

### 4. Define Output Requirements

**Output format:**
- Binary prediction: `fraud` / `legitimate`
- Optionally a **risk score** (0–1 probability) to support threshold-based actions

**Evaluation metrics (recommended for imbalanced fraud data):**
- Accuracy (baseline reporting)
- Precision, recall, F1-score (fraud class)
- ROC-AUC / PR-AUC
- Confusion matrix and false-positive analysis

**Interpretability:**
- Feature importance (tree-based models) or SHAP values for explainability

**Real-time needs:**
- Fast inference (<1s per transaction) to support live monitoring/authorization decisions

### 5. Establish Constraints and Assumptions

**Constraints:**
- Real-time or near real-time scoring required for effective prevention
- Highly imbalanced classes (fraud is rare)
- Limited or delayed labels (fraud confirmation can take days)
- Compliance requirements (auditability, privacy, secure data handling)

**Assumptions:**
- Training data is representative of real ATM traffic and fraud patterns
- A subset of transaction + behavioral signals is available at scoring time
- Fraud patterns remain reasonably stable within retraining windows (with monitoring for drift)

**Ethical consideration:**
- Minimize false positives to avoid blocking legitimate withdrawals and harming customers
- Ensure model decisions can be reviewed and appealed where necessary

### 6. Evaluate Feasibility and Impact

**Feasibility:**
- Lightweight models (logistic regression, decision trees, gradient boosting) can perform well on tabular transaction features.
- More advanced approaches (sequence models, graph-based detection for mule networks) can improve detection but require more engineering and compute.

**Impact:**
- Reduces manual fraud investigation workload
- Enables earlier intervention (alerts, step-up authentication, temporary holds)
- Helps identify emerging fraud campaigns and risky ATMs/regions

### 7. Document and Refine

All steps, datasets, assumptions, and planned workflows should be documented in a version-controlled format (e.g., `README.md` in GitHub). Updates should reflect:
- Feature set changes
- Data pipeline changes
- Model performance evolution
- Drift monitoring results and retraining schedules
- Stakeholder feedback (fraud ops, risk teams, compliance)

-----------------------------------------

## Results

Prepare a document with all Steps:
1. Title: Defining a Machine Learning Problem for ATM Fraud Detection Systems.
2. Create a GitHub repository `MLCS_Exp3`.
3. Write the document with all required constraints.
4. Attach the `README.md` file on the GitHub Repository.
5. Screenshot of GitHub Repository homepage (after push).

-----------------------------------------

## Simple code (Kaggle dataset + SMOTE + RF/XGBoost)

This repo includes a small training script at `src/train_fraud_model.py` that:
- Loads the Kaggle **Credit Card Fraud Detection** dataset (expects a `Class` label column), or falls back to a synthetic imbalanced dataset if the CSV isn’t present.
- Applies **SMOTE** on the training set.
- Trains **RandomForest** and **XGBoost** (if installed).
- Reports **Recall** and **PR-AUC**, and saves the best model to `artifacts/best_model.joblib`.

### Run (Windows PowerShell)

1. Put the Kaggle CSV at `data/creditcard.csv` (do not commit the dataset).
2. Install deps:

```bash
python -m pip install -r requirements.txt
```

3. Train:

```bash
python src/train_fraud_model.py --data data/creditcard.csv
```

If you don’t want to manually download the CSV, the script will try to auto-download the Kaggle dataset `mlg-ulb/creditcardfraud` via `kagglehub` (Kaggle credentials may still be required).

### Alternate (your exact code style: `opendatasets` + plots)

Your requested version is implemented in `src/opendatasets_rf_smote.py` and downloads the Kaggle dataset (Python 3.13 compatible) via `kagglehub`, then trains RandomForest with SMOTE and saves plots.

```bash
python -m pip install -r requirements.txt
python src/opendatasets_rf_smote.py
```

### XGBoost + feature engineering (Hour, sin/cos, high-value flag)

Your XGBoost version is implemented in `src/xgboost_feature_engineering.py`:

```bash
python src/xgboost_feature_engineering.py
```

