"""
app.py
Streamlit dashboard for interactive model-collapse experiments.

Launch with:
    streamlit run app.py
"""

import os
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiment import run_generational_experiment, run_multi_model_multi_dataset_experiments
from plots import plot_metric_curves, plot_normalized_metrics, plot_feature_entropy_variance, plot_multi_model_comparison

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Model Collapse Monitor",
    page_icon="📉",
    layout="wide",
)

st.title("📉 Model Collapse Monitor")
st.markdown(
    """
    Study **recursive synthetic data training** and its effects on classical ML classifiers.
    Inspired by _Shumailov et al. (Nature 2024)_.
    Each "generation" replaces a fraction of real training data with synthetically generated data,
    and we track how performance degrades over time.
    """
)

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Experiment Settings")

    dataset = st.selectbox(
        "Dataset",
        ["breast_cancer", "wine", "synthetic_imbalanced"],
        index=0,
    )
    classifier = st.selectbox(
        "Classifier",
        ["logreg", "svm", "tree", "knn"],
        index=0,
        help="logreg=Logistic Regression, svm=Linear SVM, tree=Decision Tree, knn=k-NN",
    )
    generator = st.selectbox(
        "Synthetic Generator",
        ["gmm", "smote"],
        index=0,
        help="gmm=Gaussian Mixture Model, smote=SMOTE oversampling",
    )
    n_generations = st.slider("Number of Generations", min_value=1, max_value=10, value=5)
    synthetic_ratio = st.slider(
        "Synthetic Ratio",
        min_value=0.0,
        max_value=0.8,
        value=0.3,
        step=0.05,
        help="Fraction of training data replaced with synthetic samples each generation.",
    )
    min_real_ratio = st.slider(
        "Minimum Real Ratio",
        min_value=0.0,
        max_value=0.8,
        value=0.0,
        step=0.05,
        help="Minimum fraction of real data always retained.",
    )
    random_seed = st.number_input("Random Seed", min_value=0, max_value=9999, value=42, step=1)

    st.markdown("---")
    run_multi = st.checkbox("🔬 Run Multi-Model Comparison", value=False)

# ── Main area ─────────────────────────────────────────────────────────────────
col_run, col_info = st.columns([1, 3])
with col_run:
    run_btn = st.button("▶ Run Experiment", type="primary", use_container_width=True)

with col_info:
    st.info(
        f"Will run **{n_generations}** generations on **{dataset}** "
        f"using **{classifier}** + **{generator}** generator, "
        f"synthetic ratio = **{synthetic_ratio:.0%}**."
    )

if run_btn:
    with st.spinner("Running generational experiment..."):
        results = run_generational_experiment(
            dataset_name=dataset,
            classifier_name=classifier,
            generator_method=generator,
            n_generations=n_generations,
            synthetic_ratio=synthetic_ratio,
            min_real_ratio=min_real_ratio,
            random_state=int(random_seed),
        )

    st.success("Experiment complete!")

    # ── Metrics table ─────────────────────────────────────────────────────────
    st.subheader("📊 Per-Generation Metrics")

    def safe_fmt(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "—"
        return f"{v:.4f}"

    rows = []
    for i, g in enumerate(results["generations"]):
        rows.append({
            "Generation": g,
            "Accuracy": safe_fmt(results["accuracy"][i]),
            "Macro F1": safe_fmt(results["macro_f1"][i]),
            "Minority F1": safe_fmt(results["minority_f1"][i]),
            "Minority Recall": safe_fmt(results["minority_recall"][i]),
            "Mean Entropy": safe_fmt(results["mean_entropy"][i]),
            "JS Divergence": safe_fmt(results["js_divergence"][i]),
            "Tail Recall": safe_fmt(results["tail_recall"][i]),
            "Norm Ratio": safe_fmt(results["norm_ratio"][i]),
            "Cosine Sim": safe_fmt(results["cosine_similarity"][i]),
        })

    df = pd.DataFrame(rows).set_index("Generation")
    st.dataframe(df, use_container_width=True)

    # ── Line charts ───────────────────────────────────────────────────────────
    st.subheader("📈 Metric Trends")

    gens = results["generations"]

    def clean_series(lst):
        return [v if v is not None and not (isinstance(v, float) and np.isnan(v)) else None for v in lst]

    col1, col2 = st.columns(2)
    with col1:
        chart_df = pd.DataFrame({
            "Accuracy": results["accuracy"],
            "Minority F1": results["minority_f1"],
        }, index=gens)
        st.line_chart(chart_df, use_container_width=True)
        st.caption("Accuracy & Minority F1")

    with col2:
        chart_df2 = pd.DataFrame({
            "Mean Entropy": results["mean_entropy"],
            "JS Divergence": results["js_divergence"],
        }, index=gens)
        st.line_chart(chart_df2, use_container_width=True)
        st.caption("Entropy & JS Divergence")

    tail_vals = [v for v in results["tail_recall"] if v is not None and not (isinstance(v, float) and np.isnan(v))]
    tail_gens = [g for g, v in zip(gens, results["tail_recall"]) if v is not None and not (isinstance(v, float) and np.isnan(v))]
    if tail_vals:
        tail_df = pd.DataFrame({"Tail Recall": tail_vals}, index=tail_gens)
        st.line_chart(tail_df, use_container_width=True)
        st.caption("Tail Recall (hardest 5% of test samples from Gen 0)")

    # ── Saved PNG plots ────────────────────────────────────────────────────────
    st.subheader("🖼️ Detailed Plot")
    with st.spinner("Generating plot..."):
        png_path = plot_metric_curves(results, OUTPUT_DIR)

    if os.path.exists(png_path):
        st.image(png_path, caption="Full Collapse Metric Curves", use_container_width=True)

    with st.expander("📐 Normalized Metrics"):
        norm_path = plot_normalized_metrics(results, OUTPUT_DIR)
        if os.path.exists(norm_path):
            st.image(norm_path, use_container_width=True)

    with st.expander("📐 Feature Entropy & Variance"):
        feat_path = plot_feature_entropy_variance(results, OUTPUT_DIR)
        if os.path.exists(feat_path):
            st.image(feat_path, use_container_width=True)

    # ── Multi-model comparison ────────────────────────────────────────────────
    if run_multi:
        st.subheader("🔬 Multi-Model Comparison")
        all_classifiers = ["logreg", "svm", "tree", "knn"]
        with st.spinner("Running all 4 classifiers on selected dataset..."):
            multi_results = run_multi_model_multi_dataset_experiments(
                datasets=[dataset],
                classifiers=all_classifiers,
                generator_method=generator,
                n_generations=n_generations,
                synthetic_ratio=synthetic_ratio,
                min_real_ratio=min_real_ratio,
                random_state=int(random_seed),
            )

        comp_path = plot_multi_model_comparison(multi_results, dataset, OUTPUT_DIR)
        if os.path.exists(comp_path):
            st.image(comp_path, caption="Classifier Comparison", use_container_width=True)

        # Summary table: Gen 0 vs last gen per classifier
        summary_rows = []
        for clf_name, res in multi_results[dataset].items():
            summary_rows.append({
                "Classifier": clf_name,
                "Acc (Gen 0)": f"{res['accuracy'][0]:.4f}",
                f"Acc (Gen {n_generations})": f"{res['accuracy'][-1]:.4f}",
                "MinF1 (Gen 0)": f"{res['minority_f1'][0]:.4f}",
                f"MinF1 (Gen {n_generations})": f"{res['minority_f1'][-1]:.4f}",
            })
        st.table(pd.DataFrame(summary_rows).set_index("Classifier"))
