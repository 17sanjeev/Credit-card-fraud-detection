# 💳 Financial Loss Optimization System
## Credit Card Fraud Detection | Production-Grade ML Project

**Author:** Sanjeev Kumar | IIT Bombay 2024
**Role:** Associate Consultant (Data Scientist) @ Virtusa


---

## 🎯 Business Problem

Credit card fraud costs the global banking industry **$32 billion annually**.

Traditional ML approaches optimize for *accuracy* — but accuracy is completely misleading when fraud is only **0.17% of transactions**.

> A model predicting "genuine" for everything gets **99.83% accuracy** but catches **zero fraud**.

**This system optimizes for what actually matters: net financial benefit.**

---

## 💡 What Makes This Different

| Approach | Typical Kaggle Project | This Project |
|----------|----------------------|--------------|
| Class Imbalance | SMOTE (synthetic data) | `scale_pos_weight` (production-grade) |
| Train-Test Split | Random shuffle | **Time-based split** (no data leakage) |
| Optimization Target | AUC-ROC or Accuracy | **Net Financial Benefit** |
| Decision Output | Binary (fraud/not fraud) | **3-Tier: APPROVE / REVIEW / DECLINE** |
| Threshold | Default 0.5 | **Business cost-optimized** |
| Primary Metric | Accuracy | **PR-AUC + KS Statistic** |
| Explainability | None | **SHAP (regulatory compliance)** |
| Probability | Raw model output | **Isotonic calibration** |

---

## 🏗️ System Architecture

```
Transaction Input
      |
Feature Engineering (Time + Amount -> 8 features)
      |
XGBoost Model (scale_pos_weight, early stopping)
      |
Isotonic Probability Calibration
      |
Expected-Cost Decision Engine:
  approve_cost = calibrated_prob x amount
  review_cost  = Rs.50 (fixed analyst cost)
  decline_cost = (1 - prob) x (Rs.200 + 1.5% x amount)
      |
Decision = argmin(approve_cost, review_cost, decline_cost)
  |-- APPROVE  (expected fraud loss is cheapest)
  |-- REVIEW   (analyst review is cheapest)
  |-- DECLINE  (false-decline cost is cheapest)
      |
Business Impact Report
```

---

## 💰 Business Cost Model

| Error Type | Description | Cost |
|-----------|-------------|------|
| **Approve fraud** | Transaction approved, amount lost | 100% of transaction amount |
| **Review (all)** | Analyst reviews transaction | Rs.50 fixed |
| **Decline genuine** | Customer blocked, friction + lost revenue | Rs.200 + 1.5% of amount |

**Decision rule:** For each transaction, compute expected cost of each action. Choose minimum.

This is a **Bayes-optimal decision rule** under the given cost assumptions.

---

## 🔧 Engineered Features

| Feature | Source | Business Meaning |
|---------|--------|-----------------|
| `hour_of_day` | Time | Intra-day fraud patterns |
| `is_night` | Time | High-risk window 10PM-6AM |
| `amount_log` | Amount | Normalize extreme right skew |
| `amount_to_median_ratio` | Amount | How unusual vs typical transaction |
| `is_micro_amount` | Amount | Amount <= Rs.1 (card-testing signal) |
| `is_high_amount` | Amount | Amount > Rs.1000 (high exposure) |
| `high_risk_combo` | Interaction | Night AND high amount |
| `card_testing_signal` | Interaction | Night AND micro amount |

> V1-V28 are PCA-transformed anonymized features. SHAP explains directional contribution only.

---

## 🧠 SHAP Explainability

**Explainability Notes:**
- SHAP values explain contributions to XGBoost raw fraud score (log-odds), not direct probability changes
- SHAP sample is fraud-enriched: all fraud transactions + 1,000 genuine transactions
- V1-V28 are anonymized PCA features — direction shown, real-world meaning unknown

| Layer | Tool | Explains |
|-------|------|----------|
| Model | XGBoost | Fraud probability from features |
| Explanation | SHAP TreeExplainer | Which features drove the probability |
| Decision | Expected-Cost | Why APPROVE / REVIEW / DECLINE |

---

## 📁 Project Structure

```
fraud_detection/
|-- notebooks/
|   |-- 01_eda.ipynb                     Business-focused EDA
|   |-- 02_feature_engineering.ipynb     8 engineered features
|   |-- 02b_validation.ipynb             Pre-modeling checks
|   |-- 03_modeling.ipynb                LR baseline + XGBoost
|   |-- 03b_decision_system.ipynb        Percentile experiment
|   |-- 03c_expected_cost_decision.ipynb Expected-cost system
|   |-- 03d_decision_fixed.ipynb         Final decision system
|   |-- 04_shap_explainability.ipynb     SHAP analysis
|-- src/
|   |-- data_loader.py                   Time-based split
|   |-- feature_engineering.py           Feature creation
|   |-- business_logic.py               Decision engine
|   |-- evaluation.py                    PR-AUC, KS, PSI
|-- app/
|   |-- app.py                           Streamlit dashboard
|-- reports/
|   |-- final_decision_comparison.csv    System comparison
|   |-- final_decision_summary.json      Final system config
|-- config.yaml                          All parameters
|-- requirements.txt                     Full dependencies
|-- requirements_streamlit.txt           Dashboard dependencies
```

---

## 🚀 How to Run

```bash
# 1. Clone repository
git clone https://github.com/YOUR_USERNAME/credit-card-fraud-detection.git
cd credit-card-fraud-detection

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add dataset
# Download creditcard.csv from Kaggle:
# https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
# Place in: data/raw/creditcard.csv

# 4. Run notebooks in order
# 01 -> 02 -> 02b -> 03 -> 03d -> 04

# 5. Launch dashboard
streamlit run app/app.py
```

---

## ⚠️ Known Limitations

| Limitation | Impact | Production Fix |
|------------|--------|----------------|
| V1-V28 anonymous PCA | Cannot explain to business | Raw transaction features |
| No customer ID | No behavioral baseline | Rolling window features |
| No merchant data | No merchant risk scores | Merchant chargeback history |
| No location data | No geographic velocity | GPS + IP features |
| REVIEW volume = 0 | Cost-aware, not a flaw | Larger amounts increase REVIEW |
| Not full regulatory compliance | SHAP is not legal compliance | Legal team review needed |

---

## 📋 Model Card

| Field | Value |
|-------|-------|
| Model | XGBoost v1.0 |
| Dataset | Kaggle Credit Card Fraud (284,807 transactions) |
| Split | Time-based 70/15/15 |
| Primary Metric | PR-AUC |
| Imbalance | scale_pos_weight (no SMOTE) |
| Calibration | Isotonic Regression |
| Decision System | Expected-Cost Minimization |
| Retraining Trigger | PSI > 0.2 or PR-AUC drops 5% |

---

## Hyperparameter Tuning - min_child_weight

We tuned `min_child_weight` systematically on the validation set instead of using the default value.

**Key Insight:** With `scale_pos_weight=577`, each fraud sample has an effective weight of 577. Setting `min_child_weight=577` means every leaf must contain at least the equivalent of ONE real fraud sample - preventing noisy near-zero-fraud leaves that cause overfitting.

| min_child_weight | PR-AUC | Notes |
|-----------------|--------|-------|
| 1 (default)     | 0.8544 | Allows noisy leaves - overfitting risk |
| 100             | 0.8515 | Worse than default |
| 300             | 0.8577 | Improving |
| **577**         | **0.8623** | **BEST - 1 fraud equivalent** |
| 1000            | 0.8584 | Slight drop |
| 1154            | 0.8587 | 2 fraud equivalents |
| 1500            | 0.8588 | Diminishing returns |
| 2000            | 0.8548 | Too strict - underfitting |

**Winner:** `min_child_weight=577`  
**Improvement:** PR-AUC 0.8544 → 0.8623 (+0.0079)

**Why 577 is mathematically optimal:**
- Below 577: Allows leaves with near-zero fraud weight → overfitting to noise
- At 577: Every leaf guaranteed to have at least one real fraud signal
- Above 577: Too strict with only 492 fraud samples → misses rare patterns

**Tuning script:** `tune_min_child_weight.py`

---

## 🔮 Future Improvements

- Optuna hyperparameter tuning — optimize directly on net business benefit
- Real-time FastAPI endpoint — sub-100ms transaction scoring
- Customer-level rolling features — behavioral signals per card
- Drift monitoring — PSI tracking with automated alerts
- Graph Neural Networks — transaction network fraud detection

---

## 🎓 Author

**Sanjeev Kumar** | IIT Bombay | Data Scientist @ Virtusa
