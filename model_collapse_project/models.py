"""
models.py
Classical classifiers and utilities for inspecting model parameters.
"""

from typing import Optional
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier


def make_classifier(name: str, random_state: int = 42):
    """
    Create a scikit-learn classifier by name.

    Parameters
    ----------
    name : str
        One of {"logreg", "svm", "tree", "knn"}.
    random_state : int

    Returns
    -------
    sklearn estimator (unfitted)
    """
    if name == "logreg":
        return LogisticRegression(max_iter=2000, penalty="l2", solver="lbfgs", random_state=random_state)
    elif name == "svm":
        return SVC(kernel="linear", probability=True, random_state=random_state)
    elif name == "tree":
        return DecisionTreeClassifier(max_depth=5, random_state=random_state)
    elif name == "knn":
        return KNeighborsClassifier(n_neighbors=5)
    else:
        raise ValueError(f"Unknown classifier '{name}'. Choose from: logreg, svm, tree, knn.")


def get_linear_weights(model) -> Optional[np.ndarray]:
    """
    Extract and flatten the coefficient vector for linear models.

    Returns the flattened weight vector for LogisticRegression or linear SVC.
    Returns None for non-linear models.

    Parameters
    ----------
    model : fitted sklearn estimator

    Returns
    -------
    np.ndarray or None
    """
    if isinstance(model, LogisticRegression) and hasattr(model, "coef_"):
        return model.coef_.ravel()
    elif isinstance(model, SVC) and model.kernel == "linear" and hasattr(model, "coef_"):
        return model.coef_.ravel()
    return None


def is_linear_model(model) -> bool:
    """
    Returns True if the model has interpretable linear coefficients.

    Parameters
    ----------
    model : sklearn estimator

    Returns
    -------
    bool
    """
    if isinstance(model, LogisticRegression):
        return True
    if isinstance(model, SVC) and model.kernel == "linear":
        return True
    return False
