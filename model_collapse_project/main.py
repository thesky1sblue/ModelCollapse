"""
main.py
CLI entry point for running model-collapse experiments without the dashboard.

Usage:
    python main.py
"""

import os
import sys

# Ensure project root is on path (handles running from any working directory)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from experiment import run_generational_experiment, run_multi_model_multi_dataset_experiments
from plots import plot_metric_curves, plot_normalized_metrics, plot_feature_entropy_variance, plot_multi_model_comparison

OUTPUT_DIR = "outputs"


def print_results_table(results: dict) -> None:
    """Pretty-print per-generation metrics to stdout."""
    cfg = results["config"]
    print(f"\n{'='*70}")
    print(f"  Dataset: {cfg['dataset']}  |  Classifier: {cfg['classifier']}  |  Generator: {cfg['generator']}")
    print(f"  Synthetic ratio: {cfg['synthetic_ratio']}  |  Min real ratio: {cfg['min_real_ratio']}")
    print(f"{'='*70}")
    print(f"{'Gen':>4}  {'Accuracy':>9}  {'MinF1':>8}  {'MacroF1':>8}  {'JSDiverg':>9}  {'TailRecall':>10}")
    print(f"{'-'*70}")

    for i, g in enumerate(results["generations"]):
        acc = results["accuracy"][i]
        mf1 = results["minority_f1"][i]
        macf1 = results["macro_f1"][i]
        js = results["js_divergence"][i]
        tr = results["tail_recall"][i]
        tr_str = f"{tr:.4f}" if tr is not None and tr == tr else "   N/A"  # nan check

        print(f"{g:>4}  {acc:>9.4f}  {mf1:>8.4f}  {macf1:>8.4f}  {js:>9.4f}  {tr_str:>10}")
    print()


def run_default_experiment():
    """Run the primary single-experiment demo."""
    print("\n>>> Running default experiment: breast_cancer / tree / gmm")

    results = run_generational_experiment(
        dataset_name="breast_cancer",
        classifier_name="tree",
        generator_method="gmm",
        n_generations=8,
        synthetic_ratio=0.5,
        min_real_ratio=0.0,
        random_state=42,
    )

    print_results_table(results)

    # Save plots
    p1 = plot_metric_curves(results, OUTPUT_DIR)
    print(f"[Plot] Metric curves saved to: {p1}")

    p2 = plot_normalized_metrics(results, OUTPUT_DIR)
    print(f"[Plot] Normalized metrics saved to: {p2}")

    p3 = plot_feature_entropy_variance(results, OUTPUT_DIR)
    print(f"[Plot] Feature stats saved to: {p3}")

    return results


def run_multi_comparison():
    """Run all dataset × classifier combinations and generate comparison plots."""
    datasets = ["breast_cancer", "wine", "synthetic_imbalanced"]
    classifiers = ["logreg", "svm", "tree", "knn"]

    print(f"\n>>> Running multi-model × multi-dataset experiments ...")
    print(f"    Datasets: {datasets}")
    print(f"    Classifiers: {classifiers}")
    print(f"    (This may take a minute...)\n")

    multi_results = run_multi_model_multi_dataset_experiments(
        datasets=datasets,
        classifiers=classifiers,
        generator_method="gmm",
        n_generations=5,
        synthetic_ratio=0.3,
        min_real_ratio=0.0,
        random_state=42,
    )

    for ds in datasets:
        path = plot_multi_model_comparison(multi_results, ds, OUTPUT_DIR)
        print(f"[Plot] Multi-model comparison ({ds}) saved to: {path}")

    # Print summary: accuracy drop per (dataset, classifier)
    print(f"\n{'='*70}")
    print("  COLLAPSE SUMMARY (Accuracy: Gen 0 → Gen 5)")
    print(f"{'='*70}")
    print(f"{'Dataset':<28}  {'Classifier':<10}  {'Gen0':>7}  {'Gen5':>7}  {'Drop':>7}")
    print(f"{'-'*70}")
    for ds in datasets:
        for clf in classifiers:
            res = multi_results[ds][clf]
            g0 = res["accuracy"][0]
            gn = res["accuracy"][-1]
            drop = g0 - gn
            print(f"{ds:<28}  {clf:<10}  {g0:>7.4f}  {gn:>7.4f}  {drop:>+7.4f}")
    print()


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Default single experiment
    run_default_experiment()

    # 2. Multi-model multi-dataset (comment out to skip for speed)
    run_multi_comparison()

    print(f"\nAll outputs saved to: ./{OUTPUT_DIR}/")
    print("Done. 🎉")
