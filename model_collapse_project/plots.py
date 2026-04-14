"""
plots.py
Visualisations for model-collapse experiments.
All functions save PNG files and return the file path.
"""

import os
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")  # non-interactive backend safe for server use
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import seaborn as sns

# ── Shared style ─────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="tab10")
COLORS = sns.color_palette("tab10")
CLASSIFIER_COLORS = {
    "logreg": COLORS[0],
    "svm": COLORS[1],
    "tree": COLORS[2],
    "knn": COLORS[3],
}
CLASSIFIER_MARKERS = {
    "logreg": "o",
    "svm": "s",
    "tree": "^",
    "knn": "D",
}


def _ensure_dir(output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)


def _safe_plot(values, generations, ax, label="", color=None, marker="o", linestyle="-"):
    """Plot a metric list, replacing None/nan with gaps."""
    gens = []
    vals = []
    for g, v in zip(generations, values):
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            gens.append(g)
            vals.append(v)
    if gens:
        ax.plot(gens, vals, marker=marker, linestyle=linestyle, label=label,
                color=color, linewidth=2, markersize=6)


def plot_metric_curves(results: Dict[str, Any], output_dir: str) -> str:
    """
    Multi-panel figure showing key collapse signals across generations.

    Panels: accuracy, minority F1, mean entropy, JS divergence,
    tail recall, and (if available) parameter drift metrics.
    """
    _ensure_dir(output_dir)
    gens = results["generations"]
    cfg = results["config"]

    has_weights = any(v is not None for v in results["norm_ratio"])
    n_panels = 6 if has_weights else 5

    fig, axes = plt.subplots(1, n_panels, figsize=(4 * n_panels, 4))
    fig.suptitle(
        f"Model Collapse — {cfg['dataset']} / {cfg['classifier']} / {cfg['generator']}\n"
        f"synthetic_ratio={cfg['synthetic_ratio']}, min_real_ratio={cfg['min_real_ratio']}",
        fontsize=11,
    )

    # Panel 0: Accuracy
    axes[0].plot(gens, results["accuracy"], marker="o", color=COLORS[0], linewidth=2)
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Generation")
    axes[0].set_ylabel("Value")

    # Panel 1: Minority F1
    axes[1].plot(gens, results["minority_f1"], marker="s", color=COLORS[1], linewidth=2)
    axes[1].set_title("Minority F1")
    axes[1].set_xlabel("Generation")

    # Panel 2: Mean Entropy
    axes[2].plot(gens, results["mean_entropy"], marker="^", color=COLORS[2], linewidth=2)
    axes[2].set_title("Mean Prediction Entropy")
    axes[2].set_xlabel("Generation")

    # Panel 3: JS Divergence
    axes[3].plot(gens, results["js_divergence"], marker="D", color=COLORS[3], linewidth=2)
    axes[3].set_title("JS Divergence\n(real vs mixed)")
    axes[3].set_xlabel("Generation")

    # Panel 4: Tail Recall
    _safe_plot(results["tail_recall"], gens, axes[4], color=COLORS[4], marker="P")
    axes[4].set_title("Tail Recall\n(hardest 5%)")
    axes[4].set_xlabel("Generation")

    # Panel 5 (optional): Parameter Drift
    if has_weights:
        ax5 = axes[5]
        _safe_plot(results["norm_ratio"], gens, ax5, label="Norm Ratio", color=COLORS[5])
        _safe_plot(results["cosine_similarity"], gens, ax5, label="Cosine Sim",
                   color=COLORS[6], linestyle="--")
        ax5.set_title("Parameter Drift\n(vs Gen 0)")
        ax5.set_xlabel("Generation")
        ax5.legend(fontsize=8)

    for ax in axes:
        ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    plt.tight_layout()
    fname = os.path.join(
        output_dir,
        f"metric_curves_{cfg['dataset']}_{cfg['classifier']}_{cfg['generator']}.png",
    )
    plt.savefig(fname, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return fname


def plot_normalized_metrics(results: Dict[str, Any], output_dir: str) -> str:
    """
    Normalize accuracy, minority F1, and mean entropy to [0, 1] and overlay them.

    Useful for seeing relative collapse speed across metrics on a single plot.
    """
    _ensure_dir(output_dir)
    gens = results["generations"]
    cfg = results["config"]

    def normalize(lst):
        arr = np.array(lst, dtype=float)
        mn, mx = np.nanmin(arr), np.nanmax(arr)
        if mx - mn < 1e-12:
            return np.zeros_like(arr)
        return (arr - mn) / (mx - mn)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(gens, normalize(results["accuracy"]), marker="o", label="Accuracy (norm)",
            color=COLORS[0], linewidth=2)
    ax.plot(gens, normalize(results["minority_f1"]), marker="s", label="Minority F1 (norm)",
            color=COLORS[1], linewidth=2)
    ax.plot(gens, normalize(results["mean_entropy"]), marker="^", label="Mean Entropy (norm)",
            color=COLORS[2], linewidth=2, linestyle="--")

    ax.set_title(
        f"Normalized Collapse Metrics — {cfg['dataset']} / {cfg['classifier']}", fontsize=11
    )
    ax.set_xlabel("Generation")
    ax.set_ylabel("Normalised Value [0, 1]")
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax.legend()

    plt.tight_layout()
    fname = os.path.join(
        output_dir,
        f"normalized_metrics_{cfg['dataset']}_{cfg['classifier']}.png",
    )
    plt.savefig(fname, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return fname


def plot_feature_entropy_variance(results: Dict[str, Any], output_dir: str) -> str:
    """
    Plot mean feature entropy and mean feature variance across generations.

    Declining feature entropy is a direct signal that synthetic data is
    losing the distributional diversity present in real data.
    """
    _ensure_dir(output_dir)
    gens = results["generations"]
    cfg = results["config"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))
    fig.suptitle(
        f"Feature Statistics Across Generations — {cfg['dataset']} / {cfg['classifier']}", fontsize=11
    )

    ax1.plot(gens, results["feature_entropy_mean"], marker="o", color=COLORS[0], linewidth=2)
    ax1.set_title("Mean Feature Entropy")
    ax1.set_xlabel("Generation")
    ax1.set_ylabel("Entropy (nats)")
    ax1.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    ax2.plot(gens, results["feature_variance_mean"], marker="s", color=COLORS[1], linewidth=2)
    ax2.set_title("Mean Feature Variance")
    ax2.set_xlabel("Generation")
    ax2.set_ylabel("Variance")
    ax2.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    plt.tight_layout()
    fname = os.path.join(
        output_dir,
        f"feature_stats_{cfg['dataset']}_{cfg['classifier']}.png",
    )
    plt.savefig(fname, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return fname


def plot_multi_model_comparison(
    multi_results: Dict[str, Dict[str, Any]],
    dataset_name: str,
    output_dir: str,
) -> str:
    """
    Compare all classifiers on a single dataset.

    Shows accuracy and minority F1 across generations for each classifier.
    """
    _ensure_dir(output_dir)

    if dataset_name not in multi_results:
        raise ValueError(f"Dataset '{dataset_name}' not found in multi_results.")

    clf_results = multi_results[dataset_name]
    classifiers = list(clf_results.keys())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    fig.suptitle(f"Multi-Model Comparison — {dataset_name}", fontsize=12)

    for clf_name in classifiers:
        res = clf_results[clf_name]
        gens = res["generations"]
        color = CLASSIFIER_COLORS.get(clf_name, None)
        marker = CLASSIFIER_MARKERS.get(clf_name, "o")

        ax1.plot(gens, res["accuracy"], marker=marker, label=clf_name,
                 color=color, linewidth=2, markersize=6)
        ax2.plot(gens, res["minority_f1"], marker=marker, label=clf_name,
                 color=color, linewidth=2, markersize=6)

    ax1.set_title("Accuracy vs Generation")
    ax1.set_xlabel("Generation")
    ax1.set_ylabel("Accuracy")
    ax1.legend(title="Classifier")
    ax1.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    ax2.set_title("Minority F1 vs Generation")
    ax2.set_xlabel("Generation")
    ax2.set_ylabel("Minority F1")
    ax2.legend(title="Classifier")
    ax2.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    plt.tight_layout()
    fname = os.path.join(output_dir, f"multi_model_comparison_{dataset_name}.png")
    plt.savefig(fname, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return fname
