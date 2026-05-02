"""
Evaluation Module
Production-grade metrics for fraud detection

Includes:
- PR-AUC (primary metric for imbalanced data)
- KS Statistic (banking standard!)
- ROC-AUC
- PSI (Population Stability Index)
- Business metrics
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_recall_curve, roc_curve,
    classification_report
)
from typing import Dict, Tuple
import logging

logger = logging.getLogger(__name__)


def calculate_ks_statistic(
    y_true: np.ndarray,
    fraud_probabilities: np.ndarray
) -> float:
    """
    KS (Kolmogorov-Smirnov) Statistic
    
    Banking standard metric! Banks use this!
    Measures maximum separation between fraud and genuine distributions
    
    KS > 40% = Good model
    KS > 60% = Very good model
    KS > 70% = Excellent model
    
    Args:
        y_true: Actual labels
        fraud_probabilities: Predicted probabilities
        
    Returns:
        KS statistic (0 to 1)
    """
    # Sort by probability descending
    df = pd.DataFrame({
        'y_true': y_true,
        'prob': fraud_probabilities
    }).sort_values('prob', ascending=False)
    
    n_fraud = df['y_true'].sum()
    n_genuine = (df['y_true'] == 0).sum()
    
    df['cum_fraud'] = df['y_true'].cumsum() / n_fraud
    df['cum_genuine'] = (1 - df['y_true']).cumsum() / n_genuine
    df['ks'] = abs(df['cum_fraud'] - df['cum_genuine'])
    
    ks = df['ks'].max()
    return ks


def calculate_psi(
    reference_probs: np.ndarray,
    current_probs: np.ndarray,
    n_bins: int = 10
) -> float:
    """
    Population Stability Index (PSI)
    
    Measures if model performance is drifting over time!
    Used for model monitoring in banking.
    
    PSI < 0.1  = No significant change ✅
    PSI 0.1-0.2 = Slight change ⚠️
    PSI > 0.2  = Major change — retrain! 🚨
    
    Args:
        reference_probs: Training set probabilities (baseline)
        current_probs: New data probabilities
        n_bins: Number of bins for histogram
        
    Returns:
        PSI value
    """
    # Create bins based on reference distribution
    bins = np.percentile(reference_probs, 
                          np.linspace(0, 100, n_bins + 1))
    bins = np.unique(bins)  # Remove duplicates
    
    # Calculate distributions
    ref_counts, _ = np.histogram(reference_probs, bins=bins)
    curr_counts, _ = np.histogram(current_probs, bins=bins)
    
    # Convert to proportions (add epsilon to avoid log(0))
    epsilon = 1e-10
    ref_prop = ref_counts / ref_counts.sum() + epsilon
    curr_prop = curr_counts / curr_counts.sum() + epsilon
    
    # PSI formula
    psi = np.sum((curr_prop - ref_prop) * np.log(curr_prop / ref_prop))
    
    return psi


def calculate_recall_at_precision(
    y_true: np.ndarray,
    fraud_probabilities: np.ndarray,
    target_precision: float = 0.95
) -> float:
    """
    Recall at fixed Precision level
    
    Business use: "What recall can we achieve while maintaining
    95% precision?" — common banking interview question!
    
    Args:
        y_true: Actual labels
        fraud_probabilities: Predicted probabilities
        target_precision: Target precision level
        
    Returns:
        Recall at target precision
    """
    precisions, recalls, thresholds = precision_recall_curve(
        y_true, fraud_probabilities
    )
    
    # Find where precision >= target
    valid_indices = np.where(precisions >= target_precision)[0]
    
    if len(valid_indices) == 0:
        return 0.0
    
    # Return maximum recall at this precision level
    recall_at_precision = recalls[valid_indices].max()
    return recall_at_precision


def evaluate_model(
    y_true: np.ndarray,
    fraud_probabilities: np.ndarray,
    threshold: float = 0.5,
    model_name: str = "Model"
) -> Dict:
    """
    Complete model evaluation with all metrics
    
    Args:
        y_true: Actual labels
        fraud_probabilities: Predicted probabilities
        threshold: Classification threshold
        model_name: Name for reporting
        
    Returns:
        Dictionary with all evaluation metrics
    """
    y_pred = (fraud_probabilities >= threshold).astype(int)
    
    # Core metrics
    roc_auc = roc_auc_score(y_true, fraud_probabilities)
    pr_auc = average_precision_score(y_true, fraud_probabilities)
    ks = calculate_ks_statistic(y_true, fraud_probabilities)
    recall_95 = calculate_recall_at_precision(y_true, fraud_probabilities, 0.95)
    
    results = {
        'model_name': model_name,
        'threshold': threshold,
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
        'ks_statistic': ks,
        'recall_at_95_precision': recall_95,
    }
    
    print_evaluation_report(results, model_name)
    return results


def print_evaluation_report(metrics: Dict, title: str = "EVALUATION REPORT"):
    """Print formatted evaluation report"""
    print("\n" + "="*60)
    print(f"  {title}")
    print("="*60)
    
    print("\n🎯 PRIMARY METRICS (Production Grade):")
    print(f"  PR-AUC (Primary):          {metrics.get('pr_auc', 0):.4f}")
    print(f"  KS Statistic (Banking):    {metrics.get('ks_statistic', 0):.4f} ({metrics.get('ks_statistic', 0)*100:.1f}%)")
    print(f"  Recall @95% Precision:     {metrics.get('recall_at_95_precision', 0):.4f}")
    
    print("\n📊 SECONDARY METRICS:")
    print(f"  ROC-AUC:                   {metrics.get('roc_auc', 0):.4f}")
    
    print("\n📋 KS INTERPRETATION:")
    ks = metrics.get('ks_statistic', 0)
    if ks > 0.7:
        print(f"  KS = {ks:.3f} → EXCELLENT model separation! ✅")
    elif ks > 0.6:
        print(f"  KS = {ks:.3f} → Very good model separation! ✅")
    elif ks > 0.4:
        print(f"  KS = {ks:.3f} → Good model separation ✅")
    else:
        print(f"  KS = {ks:.3f} → Poor separation ❌")
    print("="*60)


def compare_models(models_metrics: list) -> pd.DataFrame:
    """
    Compare multiple models side by side
    
    Args:
        models_metrics: List of metric dictionaries
        
    Returns:
        Comparison DataFrame
    """
    comparison = pd.DataFrame(models_metrics)
    comparison = comparison.set_index('model_name')
    
    cols = ['pr_auc', 'ks_statistic', 'roc_auc', 'recall_at_95_precision']
    cols = [c for c in cols if c in comparison.columns]
    
    print("\n" + "="*60)
    print("  MODEL COMPARISON")
    print("="*60)
    print(comparison[cols].round(4).to_string())
    print("="*60)
    
    return comparison[cols]
