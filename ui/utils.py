"""
Shared Streamlit utilities for dataset session management.
"""

from pathlib import Path

import streamlit as st # type: ignore

from src.config import DEFAULT_DATASET_PATH, SAMPLE_DATASET_PATH
from src.data_loader import get_active_dataset_path, get_dataset_summary, load_dataset


@st.cache_data(show_spinner="Loading job postings dataset...")
def _load_dataset_cached() -> tuple:
    """Cache dataset load for faster page navigation."""
    df = load_dataset()
    path = get_active_dataset_path()
    summary = get_dataset_summary(df)
    return df, str(path), summary


def ensure_dataset_loaded() -> bool:
    """
    Load Kaggle dataset into session state if not already loaded.

    Returns:
        True if dataset is available, False otherwise.
    """
    if st.session_state.get("dataset") is not None:
        return True

    try:
        if not DEFAULT_DATASET_PATH.exists() and not SAMPLE_DATASET_PATH.exists():
            return False
        df, source, summary = _load_dataset_cached()
        st.session_state.dataset = df
        st.session_state.dataset_source = source
        st.session_state.dataset_summary = summary
        return True
    except Exception:
        return False


def require_dataset(message: str = "Dataset not loaded. Check that `data/fake_job_postings.csv` exists."):
    """
    Ensure dataset is loaded or stop the page with a warning.

    Returns:
        DataFrame if loaded.
    """
    if not ensure_dataset_loaded():
        st.warning(message)
        st.stop()
    return st.session_state.dataset
