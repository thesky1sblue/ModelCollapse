"""
metrics.py
Collapse indicators for tabular classification experiments.

These metrics track various signals of model collapse — the degradation in
quality, diversity, and coverage that occurs when models are iteratively
trained on synthetic data derived from their own outputs.
"""

from typing import Dict, Optional, Tuple
import numpy as np
from scipy.stats import entropy as scipy_entropy
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def compute_basic_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    minority_class: int,
) -> Dict[str, float]:
    """
    Compute standard classification metrics with focus on minority class performance.

    Minority class metrics are key collapse signals: as synthetic data replaces
    real data, rare patterns are often lost first, causing minority recall to drop.

    Parameters
    ----------
    y_true : np.ndarray
    y_pred : np.ndarray
    y_proba : np.ndarray of shape (n_samples, n_classes)
    minority_class : int

    Returns
    -------
    dict with keys: accuracy, macro_f1, minority_precision, minority_recall, minority_f1
    """
    labels = np.unique(y_true)

    accuracy = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0))

    minority_precision = float(
        precision_score(y_true, y_pred, labels=[minority_class], average="micro", zero_division=0)
    )
    minority_recall = float(
        recall_score(y_true, y_pred, labels=[minority_class], average="micro", zero_division=0)
    )
    minority_f1 = float(
        f1_score(y_true, y_pred, labels=[minority_class], average="micro", zero_division=0)
    )

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "minority_precision": minority_precision,
        "minority_recall": minority_recall,
        "minority_f1": minority_f1,
    }


def mean_prediction_entropy(y_proba: np.ndarray) -> float:
    """
    Compute mean Shannon entropy of predicted class probability distributions.

    In collapse, the model often becomes overconfident on a narrow set of
    predictions, reducing average entropy toward zero.  Alternatively,
    a degenerate model may push entropy up if it cannot discriminate.

    Parameters
    ----------
    y_proba : np.ndarray of shape (n_samples, n_classes)

    Returns
    -------
    float : mean entropy (nats)
    """
    # Clip to avoid log(0)
    p = np.clip(y_proba, 1e-12, 1.0)
    # Re-normalise rows after clipping
    p = p / p.sum(axis=1, keepdims=True)
    entropies = -np.sum(p * np.log(p), axis=1)
    return float(np.mean(entropies))


def feature_entropy_and_variance(
    X: np.ndarray, n_bins: int = 20
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute per-feature entropy (of binned histogram) and variance.

    Decreasing feature entropy indicates that synthetic data concentrates
    around mode values, losing distributional diversity — a hallmark of collapse.

    Parameters
    ----------
    X : np.ndarray of shape (n_samples, n_features)
    n_bins : int

    Returns
    -------
    entropies : np.ndarray of shape (n_features,)
    variances : np.ndarray of shape (n_features,)
    """
    n_features = X.shape[1]
    entropies = np.zeros(n_features)
    variances = np.zeros(n_features)

    for i in range(n_features):
        col = X[:, i]
        variances[i] = float(np.var(col))

        # Histogram-based entropy
        counts, _ = np.histogram(col, bins=n_bins)
        counts = counts + 1e-12  # Laplace smoothing to avoid log(0)
        prob = counts / counts.sum()
        entropies[i] = float(scipy_entropy(prob))

    return entropies, variances


def parameter_drift(
    w0: Optional[np.ndarray],
    wg: Optional[np.ndarray],
) -> Dict[str, Optional[float]]:
    """
    Measure how much linear model weights have drifted from the baseline.

    Norm ratio < 1 indicates weight shrinkage (collapse of model capacity).
    Low cosine similarity indicates the model has changed its decision direction.

    Parameters
    ----------
    w0 : weight vector at generation 0 (or None for non-linear models)
    wg : weight vector at generation g (or None)

    Returns
    -------
    dict with keys: norm_ratio, cosine_similarity (both None if weights unavailable)
    """
    if w0 is None or wg is None:
        return {"norm_ratio": None, "cosine_similarity": None}

    norm_w0 = np.linalg.norm(w0)
    norm_wg = np.linalg.norm(wg)

    norm_ratio = float(norm_wg / norm_w0) if norm_w0 > 1e-12 else None

    denom = norm_w0 * norm_wg
    if denom > 1e-12:
        cosine_sim = float(np.dot(w0, wg) / denom)
    else:
        cosine_sim = None

    return {"norm_ratio": norm_ratio, "cosine_similarity": cosine_sim}


def js_divergence_real_vs_mixed(
    X_real: np.ndarray,
    X_mixed: np.ndarray,
    n_bins: int = 20,
) -> float:
    """
    Compute mean Jensen-Shannon divergence between feature distributions
    of the original real training data and the mixed (real+synthetic) training data.

    Higher JS divergence indicates the training distribution has shifted away
    from real data — a direct measure of distributional collapse.

    Parameters
    ----------
    X_real : np.ndarray of shape (n_real, n_features)
    X_mixed : np.ndarray of shape (n_mixed, n_features)
    n_bins : int

    Returns
    -------
    float : mean JS divergence across features (in [0, 1])
    """
    n_features = X_real.shape[1]
    js_per_feature = []

    for i in range(n_features):
        col_real = X_real[:, i]
        col_mixed = X_mixed[:, i]

        # Use shared bin edges for both distributions
        combined = np.concatenate([col_real, col_mixed])
        bin_min, bin_max = combined.min(), combined.max()

        if bin_max - bin_min < 1e-12:
            js_per_feature.append(0.0)
            continue

        bins = np.linspace(bin_min, bin_max, n_bins + 1)
        counts_real, _ = np.histogram(col_real, bins=bins)
        counts_mixed, _ = np.histogram(col_mixed, bins=bins)

        # Add small smoothing
        p = counts_real + 1e-12
        q = counts_mixed + 1e-12
        p = p / p.sum()
        q = q / q.sum()

        js = float(jensenshannon(p, q) ** 2)  # jensenshannon returns sqrt(JS), square it
        js_per_feature.append(js)

    return float(np.mean(js_per_feature))


def tail_coverage_recall(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    ref_true_probs: np.ndarray,
    quantile: float = 0.05,
) -> float:
    """
    Compute recall on the "hard tail" — samples the generation-0 model found most uncertain.

    As collapse progresses, the model forgets hard-to-classify examples,
    causing tail recall to drop even when overall accuracy is stable.

    Parameters
    ----------
    y_true : np.ndarray of shape (n_samples,)
    y_pred : np.ndarray of shape (n_samples,)
    ref_true_probs : np.ndarray of shape (n_samples,)
        Gen-0 model's predicted probability for the true class, per test sample.
    quantile : float
        Fraction of samples to define as "tail" (lowest confidence from Gen 0).

    Returns
    -------
    float : recall on tail subset, or np.nan if tail is empty.
    """
    threshold = np.quantile(ref_true_probs, quantile)
    tail_mask = ref_true_probs <= threshold

    if tail_mask.sum() == 0:
        return float("nan")

    y_true_tail = y_true[tail_mask]
    y_pred_tail = y_pred[tail_mask]

    # Overall recall on tail (treat as binary where correct = recall)
    correct = (y_true_tail == y_pred_tail).sum()
    return float(correct / len(y_true_tail))
