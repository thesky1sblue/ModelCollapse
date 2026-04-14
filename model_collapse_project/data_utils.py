"""
data_utils.py
Loads tabular datasets and prepares train/val/test splits with preprocessing.
"""

from typing import Tuple
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_wine, make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_dataset(name: str, random_state: int = 42) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Load a tabular dataset by name.

    Parameters
    ----------
    name : str
        One of {"breast_cancer", "wine", "synthetic_imbalanced"}.
    random_state : int

    Returns
    -------
    X_df : pd.DataFrame
    y_series : pd.Series
    """
    if name == "breast_cancer":
        data = load_breast_cancer()
        X_df = pd.DataFrame(data.data, columns=data.feature_names)
        y_series = pd.Series(data.target, name="target")

    elif name == "wine":
        data = load_wine()
        X_df = pd.DataFrame(data.data, columns=data.feature_names)
        y_series = pd.Series(data.target, name="target")

    elif name == "synthetic_imbalanced":
        X, y = make_classification(
            n_samples=2000,
            n_features=15,
            n_informative=8,
            n_redundant=3,
            n_classes=2,
            weights=[0.96, 0.04],
            flip_y=0.01,
            random_state=random_state,
        )
        feature_names = [f"feature_{i}" for i in range(X.shape[1])]
        X_df = pd.DataFrame(X, columns=feature_names)
        y_series = pd.Series(y, name="target")

    else:
        raise ValueError(f"Unknown dataset name: '{name}'. Choose from breast_cancer, wine, synthetic_imbalanced.")

    return X_df, y_series


def train_val_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    train_size: float = 0.6,
    val_size: float = 0.2,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple:
    """
    Stratified 60/20/20 split.

    Returns
    -------
    X_train, X_val, X_test, y_train, y_val, y_test
    """
    assert abs(train_size + val_size + test_size - 1.0) < 1e-6, "Splits must sum to 1."

    # First split off test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    # Then split remaining into train/val
    val_fraction_of_temp = val_size / (train_size + val_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_fraction_of_temp, random_state=random_state, stratify=y_temp
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def preprocess_features(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """
    Standardize numeric features with StandardScaler fitted on training data only.

    Returns
    -------
    X_train_scaled, X_val_scaled, X_test_scaled, scaler
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_val_scaled, X_test_scaled, scaler


def load_and_prepare_dataset(name: str, random_state: int = 42):
    """
    Convenience wrapper: load, split, and scale a dataset.

    Returns
    -------
    X_train, X_val, X_test : np.ndarray
    y_train, y_val, y_test : np.ndarray
    scaler : StandardScaler
    class_labels : np.ndarray
    """
    X_df, y_series = load_dataset(name, random_state=random_state)
    X_train_df, X_val_df, X_test_df, y_train, y_val, y_test = train_val_test_split(
        X_df, y_series, random_state=random_state
    )

    X_train, X_val, X_test, scaler = preprocess_features(X_train_df, X_val_df, X_test_df)

    y_train = y_train.values
    y_val = y_val.values
    y_test = y_test.values
    class_labels = np.unique(y_train)

    return X_train, X_val, X_test, y_train, y_val, y_test, scaler, class_labels
