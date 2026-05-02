"""
Business Logic Module — THE HEART OF THE PROJECT!
This is what separates us from Kaggle projects!

Implements:
1. Expected Loss Calculation
2. 3-Tier Decision System (APPROVE/REVIEW/DECLINE)
3. Cost-Benefit Analysis
4. Threshold Optimization
5. Business Impact Reporting

This is what banking interviewers want to see!
"""
import numpy as np
import pandas as pd
from typing import Tuple, Dict
import logging

logger = logging.getLogger(__name__)


# ============================================================
# COST MATRIX (SINGLE SOURCE OF TRUTH)
# ============================================================
FALSE_NEGATIVE_COST_MULTIPLIER = 1.0   # 100% of transaction amount
FALSE_POSITIVE_COST = 50.0              # ₹50 customer friction

# Decision tier thresholds (expected loss in ₹)
APPROVE_THRESHOLD = 100    # expected_loss < ₹100
REVIEW_THRESHOLD = 500     # ₹100-500 → REVIEW, >₹500 → DECLINE


# ============================================================
# EXPECTED LOSS CALCULATION
# ============================================================
def calculate_expected_loss(
    fraud_probability: np.ndarray,
    transaction_amount: np.ndarray
) -> np.ndarray:
    """
    Calculate Expected Loss for each transaction
    
    Formula:
    expected_loss = fraud_probability × transaction_amount
    
    Business interpretation:
    "If I approve this transaction, how much money
    am I statistically expected to lose?"
    
    Examples:
    - ₹10,000 transaction, 80% fraud prob → expected loss = ₹8,000 → DECLINE!
    - ₹100 transaction, 80% fraud prob → expected loss = ₹80 → APPROVE (low risk)
    - ₹50,000 transaction, 5% fraud prob → expected loss = ₹2,500 → DECLINE!
    
    Args:
        fraud_probability: Model predicted fraud probability (0-1)
        transaction_amount: Transaction amount in ₹
        
    Returns:
        Expected loss in ₹ for each transaction
    """
    expected_loss = fraud_probability * transaction_amount
    return expected_loss


# ============================================================
# 3-TIER DECISION SYSTEM
# ============================================================
def make_decision(
    expected_loss: np.ndarray,
    approve_threshold: float = APPROVE_THRESHOLD,
    review_threshold: float = REVIEW_THRESHOLD
) -> np.ndarray:
    """
    3-Tier Decision System based on Expected Loss
    
    APPROVE  → expected_loss < ₹100
               Low risk — let transaction pass
               
    REVIEW   → ₹100 ≤ expected_loss ≤ ₹500
               Medium risk — human review needed
               (banking fraud analyst reviews these!)
               
    DECLINE  → expected_loss > ₹500
               High risk — block transaction immediately
    
    Args:
        expected_loss: Expected loss for each transaction
        approve_threshold: Maximum EL for approval
        review_threshold: Maximum EL before decline
        
    Returns:
        Array of decisions: 'APPROVE', 'REVIEW', or 'DECLINE'
    """
    decisions = np.where(
        expected_loss < approve_threshold, 'APPROVE',
        np.where(
            expected_loss <= review_threshold, 'REVIEW',
            'DECLINE'
        )
    )
    return decisions


# ============================================================
# COST-BENEFIT ANALYSIS
# ============================================================
def calculate_business_impact(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    transaction_amounts: np.ndarray,
    fp_cost: float = FALSE_POSITIVE_COST,
    fn_cost_multiplier: float = FALSE_NEGATIVE_COST_MULTIPLIER
) -> Dict:
    """
    Calculate real business impact in ₹
    
    This is what separates business DS from academic DS!
    Banks don't care about AUC — they care about ₹ saved!
    
    Args:
        y_true: Actual labels (0=genuine, 1=fraud)
        y_pred: Predicted labels
        transaction_amounts: Amount for each transaction
        fp_cost: Cost per false positive (₹50)
        fn_cost_multiplier: Fraction of amount lost to fraud (1.0 = 100%)
        
    Returns:
        Dictionary with all business metrics
    """
    # Confusion matrix components
    tp_mask = (y_true == 1) & (y_pred == 1)  # Fraud caught!
    fp_mask = (y_true == 0) & (y_pred == 1)  # Genuine blocked!
    fn_mask = (y_true == 1) & (y_pred == 0)  # Fraud missed!
    tn_mask = (y_true == 0) & (y_pred == 0)  # Genuine approved!
    
    tp = tp_mask.sum()
    fp = fp_mask.sum()
    fn = fn_mask.sum()
    tn = tn_mask.sum()
    
    # Financial calculations
    fraud_caught_amount = (
        transaction_amounts[tp_mask].sum() * fn_cost_multiplier
    )
    fraud_missed_amount = (
        transaction_amounts[fn_mask].sum() * fn_cost_multiplier
    )
    fp_total_cost = fp * fp_cost
    
    # Net benefit
    net_benefit = fraud_caught_amount - fp_total_cost
    
    # ROI calculation
    roi = (net_benefit / fp_total_cost * 100) if fp_total_cost > 0 else float('inf')
    
    # Recall and precision
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    
    results = {
        # Confusion matrix
        'true_positives': int(tp),
        'false_positives': int(fp),
        'false_negatives': int(fn),
        'true_negatives': int(tn),
        
        # Business metrics (₹)
        'fraud_caught_amount': fraud_caught_amount,
        'fraud_missed_amount': fraud_missed_amount,
        'fp_total_cost': fp_total_cost,
        'net_benefit': net_benefit,
        'roi_percent': roi,
        
        # ML metrics
        'recall': recall,
        'precision': precision,
        'f1_score': 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    }
    
    return results


def print_business_report(impact: Dict, title: str = "BUSINESS IMPACT REPORT"):
    """
    Print formatted business impact report
    
    Args:
        impact: Dictionary from calculate_business_impact
        title: Report title
    """
    print("\n" + "="*60)
    print(f"  {title}")
    print("="*60)
    
    print("\n📊 CONFUSION MATRIX:")
    print(f"  True Positives  (Fraud Caught):   {impact['true_positives']:,}")
    print(f"  False Positives (Genuine Blocked): {impact['false_positives']:,}")
    print(f"  False Negatives (Fraud Missed):    {impact['false_negatives']:,}")
    print(f"  True Negatives  (Genuine Approved):{impact['true_negatives']:,}")
    
    print("\n💰 FINANCIAL IMPACT:")
    print(f"  Fraud Amount Caught:  ₹{impact['fraud_caught_amount']:>12,.2f}")
    print(f"  Fraud Amount Missed:  ₹{impact['fraud_missed_amount']:>12,.2f}")
    print(f"  False Positive Cost:  ₹{impact['fp_total_cost']:>12,.2f}")
    print(f"  ─────────────────────────────────────")
    print(f"  NET BENEFIT:          ₹{impact['net_benefit']:>12,.2f}")
    print(f"  ROI:                  {impact['roi_percent']:>11.1f}%")
    
    print("\n🎯 ML METRICS:")
    print(f"  Recall:    {impact['recall']:.4f} ({impact['recall']*100:.2f}%)")
    print(f"  Precision: {impact['precision']:.4f} ({impact['precision']*100:.2f}%)")
    print(f"  F1-Score:  {impact['f1_score']:.4f}")
    print("="*60)


# ============================================================
# THRESHOLD OPTIMIZATION
# ============================================================
def optimize_threshold_by_cost(
    y_true: np.ndarray,
    fraud_probabilities: np.ndarray,
    transaction_amounts: np.ndarray,
    fp_cost: float = FALSE_POSITIVE_COST,
    fn_cost_multiplier: float = FALSE_NEGATIVE_COST_MULTIPLIER,
    n_thresholds: int = 100
) -> Tuple[float, Dict]:
    """
    Find threshold that MAXIMIZES net business benefit
    
    NOT optimizing for AUC or accuracy!
    Optimizing for ₹ saved — real business metric!
    
    Args:
        y_true: Actual labels
        fraud_probabilities: Predicted fraud probabilities
        transaction_amounts: Transaction amounts
        fp_cost: Cost per false positive
        fn_cost_multiplier: Fraction of amount lost to fraud
        n_thresholds: Number of thresholds to try
        
    Returns:
        best_threshold, best_impact_dict
    """
    thresholds = np.linspace(0.01, 0.99, n_thresholds)
    
    best_threshold = 0.5
    best_net_benefit = float('-inf')
    best_impact = None
    
    results = []
    
    for threshold in thresholds:
        y_pred = (fraud_probabilities >= threshold).astype(int)
        impact = calculate_business_impact(
            y_true, y_pred, transaction_amounts,
            fp_cost, fn_cost_multiplier
        )
        
        results.append({
            'threshold': threshold,
            'net_benefit': impact['net_benefit'],
            'recall': impact['recall'],
            'precision': impact['precision'],
            'fp_cost': impact['fp_total_cost']
        })
        
        if impact['net_benefit'] > best_net_benefit:
            best_net_benefit = impact['net_benefit']
            best_threshold = threshold
            best_impact = impact
    
    logger.info(f"\n✅ Optimal threshold: {best_threshold:.4f}")
    logger.info(f"   Max net benefit: ₹{best_net_benefit:,.2f}")
    logger.info(f"   Default (0.5) threshold is SUBOPTIMAL for fraud!")
    
    return best_threshold, best_impact, pd.DataFrame(results)


# ============================================================
# DECISION SYSTEM SUMMARY
# ============================================================
def generate_decision_summary(
    fraud_probabilities: np.ndarray,
    transaction_amounts: np.ndarray,
    y_true: np.ndarray = None
) -> pd.DataFrame:
    """
    Generate complete decision summary for all transactions
    
    Args:
        fraud_probabilities: Model predictions
        transaction_amounts: Transaction amounts
        y_true: Actual labels (optional)
        
    Returns:
        DataFrame with all decisions and business metrics
    """
    expected_loss = calculate_expected_loss(
        fraud_probabilities, transaction_amounts
    )
    decisions = make_decision(expected_loss)
    
    result = pd.DataFrame({
        'fraud_probability': fraud_probabilities,
        'transaction_amount': transaction_amounts,
        'expected_loss': expected_loss,
        'decision': decisions
    })
    
    if y_true is not None:
        result['actual'] = y_true
        result['is_correct'] = (
            ((result['decision'] == 'DECLINE') & (result['actual'] == 1)) |
            ((result['decision'] == 'APPROVE') & (result['actual'] == 0))
        )
    
    # Decision distribution
    logger.info("\n📊 DECISION DISTRIBUTION:")
    dist = result['decision'].value_counts()
    total = len(result)
    for decision, count in dist.items():
        logger.info(f"  {decision}: {count:,} ({count/total*100:.1f}%)")
    
    return result
