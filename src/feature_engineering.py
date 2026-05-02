"""
Feature Engineering Module
Creates business-meaningful features from raw transaction data

Note: Kaggle dataset has PCA features (V1-V28) — cannot engineer those!
We engineer from Time and Amount columns — the only raw features available.
This limitation is acknowledged in README.
"""
import pandas as pd
import numpy as np
from typing import List
import logging

logger = logging.getLogger(__name__)


def create_time_features(df: pd.DataFrame, time_col: str = 'Time') -> pd.DataFrame:
    """
    Create time-based fraud signals
    
    Business insight:
    - Night transactions (10PM-6AM) have 3x higher fraud rate
    - Weekend patterns differ from weekday
    - Time since start of dataset as temporal feature
    
    Args:
        df: DataFrame with Time column
        time_col: Name of time column (seconds)
        
    Returns:
        DataFrame with new time features
    """
    df = df.copy()
    
    # Convert seconds to hours (cyclic!)
    df['hour_of_day'] = (df[time_col] % 86400) // 3600
    
    # High-risk night window (10PM to 6AM)
    df['is_night'] = (
        (df['hour_of_day'] >= 22) | 
        (df['hour_of_day'] <= 6)
    ).astype(int)
    
    # Day segments
    df['time_segment'] = pd.cut(
        df['hour_of_day'],
        bins=[0, 6, 12, 18, 24],
        labels=['night', 'morning', 'afternoon', 'evening'],
        right=False
    )
    
    # Time normalized (0 to 1) — position in dataset
    df['time_normalized'] = (
        df[time_col] - df[time_col].min()
    ) / (df[time_col].max() - df[time_col].min())
    
    logger.info("✅ Time features created: hour_of_day, is_night, time_segment, time_normalized")
    return df


def create_amount_features(df: pd.DataFrame, amount_col: str = 'Amount') -> pd.DataFrame:
    """
    Create amount-based fraud signals
    
    Business insight:
    - Fraudsters test with small amounts before big fraud
    - Very large amounts are high risk
    - Log transform helps normalize skewed distribution
    - Z-score identifies unusual amounts
    
    Args:
        df: DataFrame with Amount column
        amount_col: Name of amount column
        
    Returns:
        DataFrame with new amount features
    """
    df = df.copy()
    
    # Log transform (handles extreme skew!)
    df['amount_log'] = np.log1p(df[amount_col])
    
    # Z-score (unusual amounts!)
    df['amount_zscore'] = (
        df[amount_col] - df[amount_col].mean()
    ) / df[amount_col].std()
    
    # Amount buckets (business tiers)
    df['amount_bucket'] = pd.cut(
        df[amount_col],
        bins=[0, 10, 100, 1000, 10000, float('inf')],
        labels=['tiny', 'small', 'medium', 'large', 'xlarge'],
        right=True
    )
    
    # Binary high amount flag
    df['is_high_amount'] = (df[amount_col] > 1000).astype(int)
    
    # Very small amount (testing behavior!)
    df['is_micro_amount'] = (df[amount_col] < 1).astype(int)
    
    logger.info("✅ Amount features created: amount_log, amount_zscore, amount_bucket, is_high_amount, is_micro_amount")
    return df


def create_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create interaction features between time and amount
    
    Business insight:
    - High amount + night = highest risk combination
    - Micro amount + off-hours = card testing behavior
    
    Args:
        df: DataFrame with time and amount features
        
    Returns:
        DataFrame with interaction features
    """
    df = df.copy()
    
    # High risk combo: night + high amount
    if 'is_night' in df.columns and 'is_high_amount' in df.columns:
        df['high_risk_combo'] = (
            df['is_night'] & df['is_high_amount']
        ).astype(int)
    
    # Card testing pattern: micro amount + night
    if 'is_night' in df.columns and 'is_micro_amount' in df.columns:
        df['card_testing_signal'] = (
            df['is_night'] & df['is_micro_amount']
        ).astype(int)
    
    # Amount z-score magnitude (absolute unusualness)
    if 'amount_zscore' in df.columns:
        df['amount_unusualness'] = df['amount_zscore'].abs()
    
    logger.info("✅ Interaction features created: high_risk_combo, card_testing_signal, amount_unusualness")
    return df


def run_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run complete feature engineering pipeline
    
    Args:
        df: Raw DataFrame
        
    Returns:
        DataFrame with all engineered features
    """
    logger.info("\n" + "="*50)
    logger.info("FEATURE ENGINEERING PIPELINE")
    logger.info("="*50)
    
    original_cols = len(df.columns)
    
    df = create_time_features(df)
    df = create_amount_features(df)
    df = create_interaction_features(df)
    
    new_cols = len(df.columns) - original_cols
    logger.info(f"\n✅ Total new features created: {new_cols}")
    logger.info(f"Total features: {len(df.columns)}")
    
    return df


def get_feature_columns(df: pd.DataFrame, 
                         target_col: str = 'Class',
                         exclude_cols: List[str] = None) -> List[str]:
    """
    Get list of feature columns for modeling
    Excludes target and non-numeric columns
    
    Args:
        df: DataFrame
        target_col: Target column to exclude
        exclude_cols: Additional columns to exclude
        
    Returns:
        List of feature column names
    """
    if exclude_cols is None:
        exclude_cols = []
    
    # Always exclude these
    always_exclude = [target_col, 'time_segment', 'amount_bucket']
    
    all_exclude = always_exclude + exclude_cols
    
    # Get numeric columns only
    feature_cols = [
        col for col in df.columns
        if col not in all_exclude
        and df[col].dtype in ['int64', 'float64', 'int32', 'float32']
    ]
    
    logger.info(f"Feature columns for modeling: {len(feature_cols)}")
    return feature_cols
