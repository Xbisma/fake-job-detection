"""
Dataset Overview page module.
"""

from pathlib import Path

import pandas as pd
import streamlit as st

from src.data_loader import get_active_dataset_path, get_dataset_summary, load_uploaded_file
from ui.utils import ensure_dataset_loaded, require_dataset
from src.eda import get_missing_values_chart, plot_fraud_bar, plot_fraud_pie


def render_dataset():
    """Render Dataset Overview page."""
    st.markdown('<p class="main-header">Dataset Overview</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Upload and explore the Fake Job Postings dataset (Kaggle)</p>',
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader(
        "Upload CSV Dataset",
        type=["csv"],
        help="Download from Kaggle: Real or Fake? Fake Jobposting Prediction",
    )

    if uploaded is not None:
        try:
            df = load_uploaded_file(uploaded)
            st.session_state.dataset = df
            st.session_state.dataset_source = uploaded.name
            st.session_state.dataset_summary = get_dataset_summary(df)
            from ui.utils import _load_dataset_cached
            _load_dataset_cached.clear()
            st.success("Dataset uploaded successfully!")
        except Exception as e:
            st.error(f"Error loading file: {e}")
            return

    if uploaded is None:
        ensure_dataset_loaded()

    df = require_dataset()
    source = st.session_state.get("dataset_source", str(get_active_dataset_path()))
    st.success(f"Using **{Path(source).name}** — {len(df):,} job postings (Kaggle dataset)")

    summary = st.session_state.get("dataset_summary") or get_dataset_summary(df)

    # Shape metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", summary["rows"])
    c2.metric("Columns", summary["columns"])
    c3.metric("Missing Values", summary["missing_total"])
    c4.metric("Fraud Rate", f"{summary['fraud_pct']}%")

    st.markdown("### Dataset Table")
    st.dataframe(df.head(100), use_container_width=True, height=400)

    with st.expander("View Full Dataset Info"):
        st.write(f"**Shape:** {df.shape[0]} rows × {df.shape[1]} columns")
        st.write("**Column Types:**")
        st.dataframe(df.dtypes.astype(str).reset_index().rename(
            columns={"index": "Column", 0: "Type"}
        ))

    st.markdown("### Missing Values Analysis")
    col_a, col_b = st.columns(2)

    with col_a:
        missing_df = pd.DataFrame(
            list(summary["missing_by_column"].items()),
            columns=["Column", "Missing Count"],
        )
        missing_df = missing_df[missing_df["Missing Count"] > 0].sort_values(
            "Missing Count", ascending=False
        )
        if len(missing_df) > 0:
            st.dataframe(missing_df, use_container_width=True)
        else:
            st.success("No missing values in numeric summary (check per-column below).")

    with col_b:
        fig = get_missing_values_chart(df)
        st.pyplot(fig)

    st.markdown("### Fraud Distribution")
    col1, col2 = st.columns(2)
    with col1:
        st.pyplot(plot_fraud_pie(df))
    with col2:
        st.pyplot(plot_fraud_bar(df))
