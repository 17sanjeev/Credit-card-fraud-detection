"""
Credit Card Fraud Detection — Financial Decision System
Streamlit Dashboard
Author: Sanjeev Kumar | IIT Bombay
Domain: Banking & Fintech
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import json
import os
from pathlib import Path

# ── PAGE CONFIG ────────────────────────────────────────────────────
st.set_page_config(
    page_title="Fraud Detection — Financial Decision System",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── PATHS ──────────────────────────────────────────────────────────
BASE = Path(__file__).parent.parent  # project root

# ── LOAD RESOURCES ─────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load(BASE / "models" / "xgboost_fraud.pkl")

@st.cache_resource
def load_calibrator():
    try:
        return joblib.load(BASE / "models" / "probability_calibrator.pkl")
    except FileNotFoundError:
        return None

@st.cache_data
def load_test_data():
    df = pd.read_csv(BASE / "data" / "processed" / "test_features.csv")
    with open(BASE / "data" / "processed" / "feature_config.json") as f:
        cfg = json.load(f)
    return df, cfg

@st.cache_data
def load_metadata():
    try:
        with open(BASE / "models" / "model_metadata.json") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}

@st.cache_data
def load_decision_summary():
    try:
        with open(BASE / "reports" / "final_decision_summary.json") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}

@st.cache_data
def load_comparison():
    try:
        return pd.read_csv(BASE / "reports" / "final_decision_comparison.csv")
    except FileNotFoundError:
        return None

@st.cache_data
def load_shap_importance():
    try:
        return pd.read_csv(BASE / "reports" / "shap_feature_importance.csv")
    except FileNotFoundError:
        return None

# ── DECISION LOGIC (same as notebooks) ────────────────────────────
REVIEW_COST    = 50.0
FP_BASE_COST   = 200.0
FP_INTERCHANGE = 0.015

def expected_costs(p: float, amount: float):
    ca = p * amount
    cr = REVIEW_COST
    cd = (1 - p) * (FP_BASE_COST + FP_INTERCHANGE * amount)
    return ca, cr, cd

def make_decision(p: float, amount: float):
    ca, cr, cd = expected_costs(p, amount)
    costs = {"APPROVE": ca, "REVIEW": cr, "DECLINE": cd}
    return min(costs, key=costs.get), costs

# ── STYLE HELPERS ──────────────────────────────────────────────────
DECISION_COLORS = {
    "APPROVE": "#2ECC71",
    "REVIEW":  "#F39C12",
    "DECLINE": "#E74C3C",
}

def decision_badge(d: str) -> str:
    c = DECISION_COLORS.get(d, "#888")
    return f'<span style="background:{c};color:white;padding:4px 12px;border-radius:6px;font-weight:bold">{d}</span>'

# ── LOAD ALL ───────────────────────────────────────────────────────
model      = load_model()
calibrator = load_calibrator()
test_df, feature_cfg = load_test_data()
metadata   = load_metadata()
summary    = load_decision_summary()
comparison = load_comparison()
shap_imp   = load_shap_importance()

ALL_FEATURES = feature_cfg.get("all_features", [])
ENGINEERED   = feature_cfg.get("engineered_features", [])

# ── PRECOMPUTE TEST PROBABILITIES ──────────────────────────────────
@st.cache_data
def get_test_probs():
    X = test_df[ALL_FEATURES]
    raw = model.predict_proba(X)[:, 1]
    cal = calibrator.predict(raw) if calibrator else raw
    return raw, cal

raw_probs, cal_probs = get_test_probs()
amounts  = test_df["Amount"].values
y_test   = test_df["Class"].values

# ── HEADER ─────────────────────────────────────────────────────────
st.markdown(
    "<h1 style='text-align:center;margin-bottom:0'>💳 Credit Card Fraud Detection</h1>",
    unsafe_allow_html=True,
)
st.markdown(
    "<h3 style='text-align:center;color:#666;margin-top:4px'>"
    "Financial Decision System — Optimizing Expected Business Cost, Not Just Accuracy"
    "</h3>",
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='text-align:center;color:#999'>"
    "Sanjeev Kumar | IIT Bombay | Domain: Banking & Fintech"
    "</p>",
    unsafe_allow_html=True,
)
st.divider()

# ── TABS ───────────────────────────────────────────────────────────
tabs = st.tabs([
    "📊 Business Summary",
    "🎯 Decision System",
    "🔍 Transaction Scorer",
    "🧠 SHAP Explainability",
    "⚠️ Limitations",
])

# ═══════════════════════════════════════════════════════════════════
# TAB 1: BUSINESS SUMMARY
# ═══════════════════════════════════════════════════════════════════
with tabs[0]:
    st.subheader("Project Overview")

    # Project config cards
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Final Model",       "XGBoost")
    col2.metric("Imbalance Handling","scale_pos_weight")
    col3.metric("Validation",        "Time-based Split")
    col4.metric("Decision System",   "Expected-Cost")

    st.divider()

    # Model performance
    st.subheader("Model Performance")

    xgb_meta = metadata.get("xgboost", {})
    pr_auc   = xgb_meta.get("pr_auc",   None)
    roc_auc  = xgb_meta.get("roc_auc",  None)
    ks       = xgb_meta.get("ks_statistic", None)
    recall   = xgb_meta.get("recall",   None)
    nb_val   = summary.get("test_results", {}).get("expected_cost_net_benefit", None)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("PR-AUC (Primary)",  f"{pr_auc:.4f}"  if pr_auc  else "—")
    c2.metric("ROC-AUC",           f"{roc_auc:.4f}" if roc_auc else "—")
    c3.metric("KS Statistic",      f"{ks:.4f}"      if ks      else "—",
              help="Banking standard metric. KS > 0.4 = Good model.")
    c4.metric("Recall",            f"{recall:.4f}"  if recall  else "—")
    c5.metric("Net Benefit (Test)",
              f"Rs.{nb_val:,.0f}" if nb_val is not None else "—")

    st.divider()

    # Key design decisions
    st.subheader("Key Design Decisions")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("""
**What we do differently:**
- ✅ Time-based train/val/test split (not random)
- ✅ `scale_pos_weight` instead of SMOTE
- ✅ PR-AUC as primary metric (not accuracy)
- ✅ Threshold optimized on val set, reported on test
- ✅ Isotonic calibration of raw probabilities
- ✅ Expected-Cost decision system
        """)
    with col_b:
        st.markdown("""
**Why these matter:**
- Random split = future data leaks into training
- SMOTE creates synthetic fraud that doesn't exist
- Accuracy = misleading at 0.17% fraud rate
- Threshold tuning on test = optimistic results
- Raw XGBoost probs inflated by scale_pos_weight
- Fixed thresholds fail on this amount distribution
        """)

    # Cost model
    st.divider()
    st.subheader("Business Cost Model")
    st.markdown("""
| Action | Expected Cost Formula | Business Logic |
|--------|----------------------|----------------|
| **APPROVE** | `fraud_prob × amount` | If fraud — full amount lost |
| **REVIEW** | `Rs.50 fixed` | Analyst catches fraud — fixed cost |
| **DECLINE** | `(1-p) × (Rs.200 + 1.5% × amount)` | If genuine — friction + interchange loss |

**Decision rule:** Choose the action with **minimum expected cost** per transaction.
    """)

# ═══════════════════════════════════════════════════════════════════
# TAB 2: DECISION SYSTEM COMPARISON
# ═══════════════════════════════════════════════════════════════════
with tabs[1]:
    st.subheader("Decision System Comparison")

    if comparison is not None:
        # Rename for clarity
        display_df = comparison.copy()
        display_df["system"] = display_df["system"].replace({
            "Selective Percentile Risk-Tiering": "Selective Percentile Risk-Tiering (experiment)",
        })

        # Format columns
        pct_cols = ["approve_pct", "review_pct", "decline_pct", "fraud_catch_rate_pct"]
        for c in pct_cols:
            if c in display_df.columns:
                display_df[c] = display_df[c].map(lambda x: f"{x:.1f}%")

        if "net_benefit_rs" in display_df.columns:
            display_df["net_benefit_rs"] = display_df["net_benefit_rs"].map(
                lambda x: f"Rs.{x:,.0f}")

        if "is_selected" in display_df.columns:
            display_df["selected"] = display_df["is_selected"].map(
                lambda x: "✅ CHOSEN" if x else "—")
            display_df = display_df.drop(columns=["is_selected"])

        rename_map = {
            "system": "System",
            "approve_pct": "APPROVE %",
            "review_pct": "REVIEW %",
            "decline_pct": "DECLINE %",
            "fraud_catch_rate_pct": "Fraud Catch Rate",
            "fraud_in_decline": "Fraud in DECLINE",
            "fraud_in_review": "Fraud in REVIEW",
            "fraud_missed": "Fraud Missed",
            "false_declines": "False Declines",
            "review_volume": "Review Volume",
            "net_benefit_rs": "Net Benefit",
            "selected": "Selected?",
        }
        display_df = display_df.rename(columns=rename_map)
        st.dataframe(display_df, use_container_width=True)
    else:
        st.info("Run 03d_decision_fixed.ipynb first to generate comparison data.")

    # Selection rationale
    st.divider()
    st.subheader("Why Expected-Cost System Was Chosen")

    nb_pct = summary.get("test_results", {}).get("percentile_net_benefit", None)
    nb_ec  = summary.get("test_results", {}).get("expected_cost_net_benefit", None)

    if nb_pct and nb_ec:
        st.info(
            f"**Note on net benefit:** Selective Percentile = Rs.{nb_pct:,.0f} | "
            f"Expected-Cost = Rs.{nb_ec:,.0f}. "
            f"The percentile system has a slightly higher numerical net benefit. "
            f"However Expected-Cost is selected for the reasons below."
        )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
**Expected-Cost is selected because:**
1. Every decision has explicit cost justification
2. Interpretable to risk and compliance teams
3. Stable — not sensitive to EL distribution ties
4. Review volume is a model output, not a quota
5. Works on any amount distribution
        """)
    with col2:
        note_pct = summary.get("note_on_percentile", "")
        note_rev = summary.get("note_on_zero_review", "")
        if note_pct:
            st.markdown(
                "**Why Percentile is experiment only:**\n\n"
                "Percentile system is an experiment only. Zero EL ties after calibration "
                "prevent the intended 5/15 split from being achieved. "
                "It is not used in production."
            )
        if note_rev:
            st.divider()
            st.markdown(
                "**Why REVIEW volume is zero:**\n\n"
                "REVIEW volume is zero because with average transaction ~Rs.88 "
                "and review cost Rs.50, manual review is rarely the minimum-cost action. "
                "This reflects cost-aware decisioning, not a model flaw. "
                "In production with larger transactions, REVIEW volume would increase."
            )

# ═══════════════════════════════════════════════════════════════════
# TAB 3: INTERACTIVE TRANSACTION SCORER
# ═══════════════════════════════════════════════════════════════════
with tabs[2]:
    st.subheader("Transaction Scoring — Expected-Cost Decision System")

    score_mode = st.radio(
        "Choose scoring mode:",
        ["Select from test data", "Enter custom values"],
        horizontal=True,
    )

    st.divider()

    if score_mode == "Select from test data":
        # Let user filter by class
        filter_col1, filter_col2 = st.columns([1, 3])
        with filter_col1:
            show_class = st.selectbox(
                "Filter by actual class:",
                ["All", "Fraud only", "Genuine only"],
            )
        with filter_col2:
            if show_class == "Fraud only":
                valid_idx = np.where(y_test == 1)[0]
            elif show_class == "Genuine only":
                valid_idx = np.where(y_test == 0)[0]
            else:
                valid_idx = np.arange(len(y_test))

            txn_idx = st.slider(
                f"Transaction index (from {len(valid_idx):,} matching):",
                0, len(valid_idx) - 1, 0,
            )
            selected_test_idx = int(valid_idx[txn_idx])

        # Get values
        amount  = float(amounts[selected_test_idx])
        raw_p   = float(raw_probs[selected_test_idx])
        cal_p   = float(cal_probs[selected_test_idx])
        actual  = int(y_test[selected_test_idx])

    else:  # custom
        col_a, col_b = st.columns(2)
        with col_a:
            amount = st.number_input("Transaction Amount (Rs.)", 1.0, 100000.0, 500.0, step=50.0)
        with col_b:
            cal_p = st.slider("Fraud Probability (calibrated)", 0.0, 1.0, 0.05, step=0.001)
        raw_p  = cal_p
        actual = None
        selected_test_idx = None

    # Compute costs and decision
    decision, costs = make_decision(cal_p, amount)
    ca, cr, cd = costs["APPROVE"], costs["REVIEW"], costs["DECLINE"]

    st.divider()

    # Display results
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Amount",        f"Rs.{amount:,.2f}")
    c2.metric("Raw Fraud Prob", f"{raw_p:.6f}")
    c3.metric("Calibrated Prob", f"{cal_p:.6f}")
    if actual is not None:
        c4.metric("Actual Class", "🔴 FRAUD" if actual else "🟢 GENUINE")

    st.divider()
    st.subheader("Expected Cost of Each Action")

    col_approve, col_review, col_decline = st.columns(3)

    approve_selected = decision == "APPROVE"
    review_selected  = decision == "REVIEW"
    decline_selected = decision == "DECLINE"

    with col_approve:
        st.metric(
            "APPROVE",
            f"Rs.{ca:.4f}",
            delta="← CHOSEN (min cost)" if approve_selected else None,
            delta_color="normal" if approve_selected else "off",
        )
        st.caption("Expected fraud loss = p × amount")
    with col_review:
        st.metric(
            "REVIEW",
            f"Rs.{cr:.2f}",
            delta="← CHOSEN (min cost)" if review_selected else None,
            delta_color="normal" if review_selected else "off",
        )
        st.caption("Fixed analyst cost = Rs.50")
    with col_decline:
        st.metric(
            "DECLINE",
            f"Rs.{cd:.4f}",
            delta="← CHOSEN (min cost)" if decline_selected else None,
            delta_color="normal" if decline_selected else "off",
        )
        st.caption("Expected FP cost = (1-p) × (Rs.200 + 1.5% × amount)")

    st.divider()

    # Final decision banner
    dec_color = DECISION_COLORS[decision]
    st.markdown(
        f"<div style='background:{dec_color};color:white;padding:16px 24px;"
        f"border-radius:10px;text-align:center;font-size:1.4rem;font-weight:bold'>"
        f"FINAL DECISION: {decision}"
        f"</div>",
        unsafe_allow_html=True,
    )
    st.caption(
        f"Minimum expected cost action: APPROVE=Rs.{ca:.4f} | "
        f"REVIEW=Rs.{cr:.2f} | DECLINE=Rs.{cd:.4f}"
    )

    # SHAP for selected transaction
    if selected_test_idx is not None:
        st.divider()
        with st.expander("Show top SHAP drivers for this transaction"):
            if shap_imp is not None:
                st.markdown(
                    "**Note:** SHAP values show contribution to XGBoost raw fraud score. "
                    "V1–V28 are anonymous PCA features — direction shown, not real-world meaning."
                )
                st.dataframe(
                    shap_imp[["feature", "mean_abs_shap", "type", "business_meaning"]].head(10),
                    use_container_width=True,
                )
            else:
                st.info("Run 04_shap_explainability.ipynb to generate SHAP data.")

    # Batch view
    st.divider()
    st.subheader("Test Set Decision Distribution Overview")
    decisions_all = [make_decision(p, a)[0] for p, a in zip(cal_probs, amounts)]
    dist = pd.Series(decisions_all).value_counts()

    col1, col2, col3 = st.columns(3)
    col1.metric("🟢 APPROVE", f"{dist.get('APPROVE', 0):,}",
                f"{dist.get('APPROVE',0)/len(decisions_all)*100:.1f}%")
    col2.metric("🟡 REVIEW",  f"{dist.get('REVIEW',  0):,}",
                f"{dist.get('REVIEW', 0)/len(decisions_all)*100:.1f}%")
    col3.metric("🔴 DECLINE", f"{dist.get('DECLINE', 0):,}",
                f"{dist.get('DECLINE',0)/len(decisions_all)*100:.1f}%")

    st.caption(
        "Note: Zero REVIEW volume reflects cost-aware decisioning. "
        "With average transaction ~Rs.88, the Rs.50 review cost is rarely the minimum option. "
        "This is not a flaw — it reflects economic reality of this dataset."
    )

# ═══════════════════════════════════════════════════════════════════
# TAB 4: SHAP EXPLAINABILITY
# ═══════════════════════════════════════════════════════════════════
with tabs[3]:
    st.subheader("SHAP Explainability")

    st.info(
        "**Two-layer explanation:**  \n"
        "SHAP explains the **fraud probability** (model layer).  \n"
        "Expected-Cost logic explains the **APPROVE / REVIEW / DECLINE** decision (business layer).  \n"
        "Both layers are needed for complete explainability."
    )

    st.markdown("""
**SHAP Notes:**
- SHAP values explain contributions to XGBoost **raw fraud score / log-odds**, not probability percentage changes directly.
- SHAP sample is **fraud-enriched**: all fraud transactions + 1,000 genuine transactions.
- V1–V28 are anonymized PCA features — SHAP explains directional contribution, not real-world business meaning.
    """)

    st.divider()

    # Summary plot
    summary_path = BASE / "reports" / "shap_summary.png"
    bar_path     = BASE / "reports" / "shap_bar.png"

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("SHAP Summary Plot")
        if summary_path.exists():
            st.image(str(summary_path), use_column_width=True)
            st.caption(
                "Red = high feature value pushes toward FRAUD. "
                "Blue = low feature value pushes toward GENUINE."
            )
        else:
            st.info("Run 04_shap_explainability.ipynb to generate this plot.")

    with col2:
        st.subheader("SHAP Bar Plot")
        if bar_path.exists():
            st.image(str(bar_path), use_column_width=True)
            st.caption(
                "Green bars = engineered features (interpretable business meaning). "
                "Blue bars = anonymous V features."
            )
        else:
            st.info("Run 04_shap_explainability.ipynb to generate this plot.")

    st.divider()

    # Feature importance table
    st.subheader("Top 10 SHAP Feature Importance")
    if shap_imp is not None:
        top10 = shap_imp.head(10)[
            ["feature", "mean_abs_shap", "type", "business_meaning"]
        ].copy()
        top10.columns = ["Feature", "Mean |SHAP|", "Type", "Business Meaning"]
        top10["Mean |SHAP|"] = top10["Mean |SHAP|"].map(lambda x: f"{x:.4f}")
        st.dataframe(top10, use_container_width=True)
    else:
        st.info("Run 04_shap_explainability.ipynb to generate SHAP importance data.")

    st.divider()

    # Engineered feature plot
    eng_path = BASE / "reports" / "shap_engineered_features.png"
    if eng_path.exists():
        st.subheader("Engineered Feature Impact")
        st.image(str(eng_path), use_column_width=True)
        st.caption(
            "These features were created from Time and Amount columns. "
            "Their SHAP values have interpretable business meaning."
        )

    st.divider()

    # Feature meaning reference
    st.subheader("Engineered Feature Business Meanings")
    meaning_data = {
        "Feature": [
            "is_night", "amount_log", "amount_to_median_ratio",
            "is_micro_amount", "is_high_amount",
            "high_risk_combo", "card_testing_signal", "hour_of_day"
        ],
        "Business Meaning": [
            "Transaction between 10PM and 6AM — high-risk window",
            "Log-transformed amount — normalises extreme right skew",
            "How unusual is this amount vs typical (train median)?",
            "Amount <= Rs.1 — card-testing signal before large fraud",
            "Amount > Rs.1000 — high financial exposure",
            "Night AND high amount — worst-case combination",
            "Night AND micro amount — pre-fraud card testing pattern",
            "Hour of day (0–23) — captures intra-day fraud patterns",
        ],
        "Note": [
            "Interpretable", "Interpretable", "Interpretable",
            "Interpretable", "Interpretable",
            "Interpretable", "Interpretable", "Interpretable",
        ]
    }
    st.dataframe(pd.DataFrame(meaning_data), use_container_width=True)

    st.markdown("""
> **V1–V28 Limitation:**  
> V1–V28 are anonymized PCA-transformed features from the Kaggle dataset.  
> SHAP shows their **directional contribution** to fraud probability  
> but does **not** reveal their real-world business meaning.  
> In a production system, these would be raw features (merchant, location, device)  
> with fully interpretable SHAP explanations.
    """)

# ═══════════════════════════════════════════════════════════════════
# TAB 5: KNOWN LIMITATIONS
# ═══════════════════════════════════════════════════════════════════
with tabs[4]:
    st.subheader("Known Limitations — Honest Assessment")

    st.markdown("""
This project is built to demonstrate production-grade thinking on a constrained dataset.
The limitations below are acknowledged explicitly — hiding them would be dishonest.
    """)

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Dataset Limitations")
        limits = [
            ("PCA features V1–V28",
             "Original feature meaning is lost. SHAP shows direction only."),
            ("No customer ID",
             "Cannot build customer-level features or detect behavioural anomalies."),
            ("No merchant data",
             "Cannot compute merchant-level chargeback rates or risk scores."),
            ("No device fingerprint",
             "Cannot detect new device or impossible travel signals."),
            ("No location data",
             "Cannot compute geographic velocity — one of the strongest fraud signals."),
            ("Static dataset",
             "No concept drift detection. Real systems retrain monthly."),
            ("72 fraud cases in test set",
             "Business metrics may be noisy. More data would stabilise results."),
        ]
        for title, detail in limits:
            with st.expander(f"⚠️ {title}"):
                st.write(detail)

    with col2:
        st.markdown("### Modelling Limitations")
        model_limits = [
            ("REVIEW volume is zero",
             "With average transaction ~Rs.88, the Rs.50 review cost is rarely "
             "the minimum option. This is cost-aware decisioning, not a flaw. "
             "In a real production system with larger amounts, REVIEW volume would increase."),
            ("SHAP sample is fraud-enriched",
             "Global SHAP plots use all fraud + 1,000 genuine — not representative "
             "of production distribution. Done to ensure fraud patterns are visible."),
            ("SHAP explains log-odds not probability",
             "SHAP values are contributions to raw XGBoost score. "
             "They are not direct percentage probability changes."),
            ("No real-time streaming",
             "This is batch scoring. Production fraud systems score in <100ms "
             "on live transaction streams."),
            ("Not full regulatory compliance",
             "Full compliance requires bias testing (ECOA, FCRA), adverse action "
             "notices, model governance, and legal review — outside scope here."),
            ("Calibration trained on train set",
             "Isotonic calibrator was fit on training predictions. "
             "Calibration quality depends on train-test distribution similarity."),
        ]
        for title, detail in model_limits:
            with st.expander(f"⚠️ {title}"):
                st.write(detail)

    st.divider()

    st.subheader("What a Real Production System Would Add")
    st.markdown("""
| Feature | This Project | Real Production System |
|---------|-------------|-----------------|
| Features | Time + Amount + V1-V28 (PCA) | Merchant, location, device, customer history |
| Customer context | None | 200+ rolling window features per card |
| Decision speed | Batch | < 100ms real-time |
| Model monitoring | Not implemented | PSI, AUC tracking, drift alerts |
| Retraining | Manual | Automated monthly pipeline |
| Explainability | SHAP on anonymised features | SHAP on interpretable raw features |
| Compliance | Not implemented | ECOA, FCRA, legal review |
| A/B testing | Not implemented | Control vs treatment deployment |
    """)

    st.divider()

    st.subheader("Future Improvements")
    st.markdown("""
- **Optuna hyperparameter tuning** — Bayesian optimisation directly on net business benefit
- **Real merchant/location features** — via synthetic data generation or different dataset
- **BERT-based transaction description NLP** — for e-commerce fraud patterns
- **Customer-level sequence modelling** — LSTM on transaction history
- **Real-time FastAPI endpoint** — for production scoring demonstration
- **Drift monitoring dashboard** — PSI tracking over time
    """)