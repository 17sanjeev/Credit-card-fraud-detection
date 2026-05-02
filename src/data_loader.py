"""
Data Loader Module
Handles data loading and time-based splitting
Production-grade: NO random splits!
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_raw_data(filepath: str) -> pd.DataFrame:
    """
    Load raw credit card transaction data
    
    Args:
        filepath: Path to creditcard.csv
        
    Returns:
        DataFrame with raw data
    """
    logger.info(f"Loading data from {filepath}")
    
    df = pd.read_csv(filepath)
    
    # Basic validation
    required_cols = ['Time', 'Amount', 'Class']
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    
    logger.info(f"Data loaded: {df.shape[0]:,} rows, {df.shape[1]} columns")
    logger.info(f"Fraud rate: {df['Class'].mean():.4%}")
    logger.info(f"Time range: {df['Time'].min():.0f}s to {df['Time'].max():.0f}s")
    
    return df


def time_based_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    target_col: str = 'Class',
    time_col: str = 'Time'
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split data based on TIME not randomly!
    
    Why time-based?
    - Fraud patterns change over time
    - Random split = data leakage (future info in training!)
    - Time-based = realistic evaluation
    
    Args:
        df: Raw dataframe
        train_ratio: Fraction for training (earliest data)
        val_ratio: Fraction for validation
        target_col: Target column name
        time_col: Time column name
        
    Returns:
        train, val, test DataFrames
    """
    # Sort by time FIRST (critical!)
    df = df.sort_values(time_col).reset_index(drop=True)
    
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    
    train = df.iloc[:train_end]
    val = df.iloc[train_end:val_end]
    test = df.iloc[val_end:]
    
    # Log split statistics
    logger.info("\n" + "="*50)
    logger.info("TIME-BASED DATA SPLIT")
    logger.info("="*50)
    logger.info(f"Train: {len(train):,} rows | Fraud: {train[target_col].mean():.4%}")
    logger.info(f"Val:   {len(val):,} rows | Fraud: {val[target_col].mean():.4%}")
    logger.info(f"Test:  {len(test):,} rows | Fraud: {test[target_col].mean():.4%}")
    logger.info("="*50)
    
    # Validate no data leakage
    assert train[time_col].max() <= val[time_col].min(), "Train/Val time overlap!"
    assert val[time_col].max() <= test[time_col].min(), "Val/Test time overlap!"
    logger.info("✅ No time-based data leakage confirmed!")
    
    return train, val, test


def get_features_target(
    df: pd.DataFrame,
    target_col: str = 'Class',
    drop_cols: list = None
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Separate features and target
    
    Args:
        df: DataFrame
        target_col: Target column
        drop_cols: Additional columns to drop
        
    Returns:
        X (features), y (target)
    """
    if drop_cols is None:
        drop_cols = []
    
    cols_to_drop = [target_col] + drop_cols
    cols_to_drop = [c for c in cols_to_drop if c in df.columns]
    
    X = df.drop(columns=cols_to_drop)
    y = df[target_col]
    
    return X, y


def calculate_scale_pos_weight(y_train: pd.Series) -> float:
    """
    Calculate scale_pos_weight for XGBoost
    Replaces SMOTE — production-grade approach!
    
    scale_pos_weight = count(negative) / count(positive)
    
    Args:
        y_train: Training target series
        
    Returns:
        scale_pos_weight value
    """
    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    weight = neg / pos
    
    logger.info(f"Genuine transactions: {neg:,}")
    logger.info(f"Fraud transactions: {pos:,}")
    logger.info(f"scale_pos_weight: {weight:.2f}")
    logger.info("✅ Using scale_pos_weight (NOT SMOTE!)")
    
    return weight
