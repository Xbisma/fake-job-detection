"""
Model Training page module.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from src.config import METRICS_PATH, MODEL_PATH
from src.model_training import load_trained_model, train_all_models
from ui.utils import require_dataset


def render_training():
    """Render model training and evaluation page."""
    st.markdown('<p class="main-header">Model Training</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Train and compare Logistic Regression, Naive Bayes, Random Forest, SVM</p>',
        unsafe_allow_html=True,
    )

    df = require_dataset()
    st.caption(f"Training on **{len(df):,}** listings from Kaggle dataset. First run may take 5–15 minutes.")

    model, vectorizer, cached_metrics = load_trained_model()
    if model is not None:
        st.success(f"Loaded saved model from `{MODEL_PATH.name}`")

    col1, col2 = st.columns([1, 2])
    with col1:
        train_btn = st.button("Train All Models", type="primary", use_container_width=True)
        st.caption("Full dataset (~17,880 rows): allow 5–15 minutes.")

    if train_btn:
        progress = st.progress(0)
        status = st.empty()

        def callback(step, total, msg):
            progress.progress(step / total)
            status.text(msg)

        with st.spinner("Training models..."):
            try:
                result = train_all_models(df, progress_callback=callback)
                st.session_state.training_result = result
                st.session_state.metrics = result["metrics"]
                progress.progress(1.0)
                status.text("Training complete!")
                st.success(f"Best model: **{result['best_model_name']}** (saved to models/)")
            except Exception as e:
                st.error(f"Training failed: {e}")
                st.stop()

    metrics = st.session_state.get("metrics")
    if metrics is None and cached_metrics is not None:
        metrics = cached_metrics
        st.session_state.metrics = metrics

    if metrics is None:
        st.info("Click **Train All Models** to start training and view results.")
        return

    results = metrics.get("results", {})
    if not results:
        return

    st.markdown("### Model Comparison")
    comparison = pd.DataFrame(
        {
            name: {
                "Accuracy": f"{r['accuracy']:.4f}",
                "Precision": f"{r['precision']:.4f}",
                "Recall": f"{r['recall']:.4f}",
                "F1-Score": f"{r['f1']:.4f}",
            }
            for name, r in results.items()
        }
    ).T
    st.dataframe(comparison, use_container_width=True)

    # Accuracy comparison chart
    names = list(results.keys())
    accuracies = [results[n]["accuracy"] for n in names]
    f1_scores = [results[n]["f1"] for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    x = np.arange(len(names))
    width = 0.35
    axes[0].bar(x - width / 2, accuracies, width, label="Accuracy", color="#667eea")
    axes[0].bar(x + width / 2, f1_scores, width, label="F1-Score", color="#764ba2")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=15, ha="right")
    axes[0].set_ylabel("Score")
    axes[0].set_title("Accuracy & F1-Score Comparison")
    axes[0].legend()
    axes[0].set_ylim(0, 1.05)

    metrics_names = ["precision", "recall", "f1"]
    x2 = np.arange(len(names))
    w = 0.25
    for i, m in enumerate(metrics_names):
        vals = [results[n][m] for n in names]
        axes[1].bar(x2 + i * w, vals, w, label=m.capitalize())
    axes[1].set_xticks(x2 + w)
    axes[1].set_xticklabels(names, rotation=15, ha="right")
    axes[1].set_title("Precision, Recall, F1 by Model")
    axes[1].legend()
    axes[1].set_ylim(0, 1.05)

    plt.tight_layout()
    st.pyplot(fig)

    st.markdown(f"### Best Model: {metrics.get('best_model', 'N/A')}")
    st.write(f"Train size: {metrics.get('train_size', 'N/A')} | Test size: {metrics.get('test_size', 'N/A')}")

    selected = st.selectbox("View detailed results for:", names)
    if selected:
        r = results[selected]
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Confusion Matrix")
            cm = np.array(r["confusion_matrix"])
            fig, ax = plt.subplots(figsize=(5, 4))
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=["Real", "Fake"],
                yticklabels=["Real", "Fake"],
                ax=ax,
            )
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_title(f"Confusion Matrix — {selected}")
            st.pyplot(fig)

        with col2:
            st.markdown("#### Classification Report")
            st.code(r["classification_report"], language=None)
