"""
synthetic.py
Synthetic tabular data generators that approximate "model-generated data".
Used to simulate recursive synthetic training (model collapse scenario).
"""

from typing import Tuple
import numpy as np
from sklearn.mixture import GaussianMixture


class SyntheticGenerator:
    """
    Generates synthetic tabular data by fitting a generative model per class.

    Supported methods:
      - "gmm"  : Gaussian Mixture Model per class label.
      - "smote": SMOTE-based oversampling (from imbalanced-learn).

    In the collapse scenario, each generation trains a new classifier on data
    that increasingly contains synthetic samples, potentially losing tail
    diversity over time.
    """

    def __init__(self, method: str = "gmm", n_components: int = 2, random_state: int = 42):
        """
        Parameters
        ----------
        method : str
            "gmm" or "smote".
        n_components : int
            Number of GMM components per class (used only for GMM).
        random_state : int
        """
        if method not in ("gmm", "smote"):
            raise ValueError(f"Unknown method '{method}'. Choose 'gmm' or 'smote'.")
        self.method = method
        self.n_components = n_components
        self.random_state = random_state

        self._gmms: dict = {}
        self._class_probs: np.ndarray = np.array([])
        self._classes: np.ndarray = np.array([])
        self._X_fit: np.ndarray = np.array([])
        self._y_fit: np.ndarray = np.array([])
        self._rng = np.random.default_rng(random_state)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Fit the generative model on the provided training data.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
        y : np.ndarray of shape (n_samples,)
        """
        self._classes, counts = np.unique(y, return_counts=True)
        self._class_probs = counts / counts.sum()
        self._X_fit = X.copy()
        self._y_fit = y.copy()

        if self.method == "gmm":
            self._gmms = {}
            for cls in self._classes:
                X_cls = X[y == cls]
                n_comp = min(self.n_components, len(X_cls))
                gmm = GaussianMixture(
                    n_components=n_comp,
                    covariance_type="full",
                    random_state=self.random_state,
                    reg_covar=1e-4,
                )
                gmm.fit(X_cls)
                self._gmms[cls] = gmm

        # For SMOTE, we store X and y; actual resampling happens in sample()

    def sample(self, n_samples: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate synthetic samples.

        Parameters
        ----------
        n_samples : int
            Number of synthetic points to generate.

        Returns
        -------
        X_syn : np.ndarray of shape (n_samples, n_features)
        y_syn : np.ndarray of shape (n_samples,)
        """
        if n_samples <= 0:
            return np.empty((0, self._X_fit.shape[1])), np.empty(0, dtype=int)

        if self.method == "gmm":
            return self._sample_gmm(n_samples)
        else:
            return self._sample_smote(n_samples)

    def _sample_gmm(self, n_samples: int) -> Tuple[np.ndarray, np.ndarray]:
        """Sample from per-class Gaussian Mixture Models."""
        # Allocate samples per class according to empirical class distribution
        class_counts = self._rng.multinomial(n_samples, self._class_probs)

        X_parts = []
        y_parts = []
        for cls, cnt in zip(self._classes, class_counts):
            if cnt == 0:
                continue
            gmm = self._gmms[cls]
            X_cls, _ = gmm.sample(cnt)
            X_parts.append(X_cls)
            y_parts.append(np.full(cnt, cls, dtype=int))

        X_syn = np.vstack(X_parts)
        y_syn = np.concatenate(y_parts)

        # Shuffle
        idx = self._rng.permutation(len(y_syn))
        return X_syn[idx], y_syn[idx]

    def _sample_smote(self, n_samples: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Use SMOTE to oversample minority class, then randomly subsample to n_samples.
        Falls back to GMM if imbalanced-learn is unavailable.
        """
        try:
            from imblearn.over_sampling import SMOTE
        except ImportError:
            # Graceful fallback to GMM
            self.method = "gmm"
            self.fit(self._X_fit, self._y_fit)
            return self._sample_gmm(n_samples)

        # Determine target counts for SMOTE (make classes equal)
        _, counts = np.unique(self._y_fit, return_counts=True)
        majority_count = counts.max()
        sampling_strategy = {
            cls: majority_count
            for cls, cnt in zip(self._classes, counts)
            if cnt < majority_count
        }

        try:
            smote = SMOTE(
                sampling_strategy=sampling_strategy,
                random_state=self.random_state,
                k_neighbors=min(5, counts.min() - 1),
            )
            X_res, y_res = smote.fit_resample(self._X_fit, self._y_fit)
        except Exception:
            # If SMOTE fails (too few samples), fall back to original data + tiny noise
            X_res, y_res = self._X_fit.copy(), self._y_fit.copy()

        # Extract only the synthetic portion (beyond original size)
        n_original = len(self._X_fit)
        if len(X_res) <= n_original:
            # No new samples generated; duplicate with noise
            X_syn_pool = X_res + self._rng.normal(0, 0.01, X_res.shape)
            y_syn_pool = y_res.copy()
        else:
            X_syn_pool = X_res[n_original:]
            y_syn_pool = y_res[n_original:]

        # Subsample to n_samples (or repeat if pool is small)
        if len(X_syn_pool) >= n_samples:
            idx = self._rng.choice(len(X_syn_pool), n_samples, replace=False)
        else:
            idx = self._rng.choice(len(X_syn_pool), n_samples, replace=True)

        return X_syn_pool[idx], y_syn_pool[idx]
