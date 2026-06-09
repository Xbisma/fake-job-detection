"""
Fake Job Listing Detection System - Main Streamlit Application

Run with: streamlit run app.py
"""

import sys
from pathlib import Path

# Ensure project root is on Python path
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st # type: ignore

from ui.page_dataset import render_dataset
from ui.page_eda import render_eda
from ui.page_home import render_home
from ui.page_insights import render_insights
from ui.page_predict import render_predict
from ui.page_preprocessing import render_preprocessing
from ui.page_training import render_training
from ui.page_trends import render_trends
from ui.styles import inject_custom_css
from src.data_loader import get_active_dataset_path
from ui.utils import ensure_dataset_loaded

# Page configuration
st.set_page_config(
    page_title="Fake Job Detection System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inject custom CSS
st.markdown(inject_custom_css(), unsafe_allow_html=True)

# Initialize session state
if "dataset" not in st.session_state:
    st.session_state.dataset = None
if "metrics" not in st.session_state:
    st.session_state.metrics = None

# Auto-load dataset from data/fake_job_postings.csv on startup
ensure_dataset_loaded()

# Sidebar navigation
PAGES = {
    "🏠 Home": render_home,
    "📊 Dataset Overview": render_dataset,
    "🧹 Data Preprocessing": render_preprocessing,
    "📈 Exploratory Analysis": render_eda,
    "Job Market Trends": render_trends,
    "🤖 Model Training": render_training,
    "🔮 Fraud Prediction": render_predict,
    "📋 Results & Insights": render_insights,
}

with st.sidebar:
    st.markdown("## 🔍 Navigation")
    st.markdown("---")
    selection = st.radio(
        "Go to",
        list(PAGES.keys()),
        label_visibility="collapsed",
    )
    st.markdown("---")
    if st.session_state.get("dataset") is not None:
        summary = st.session_state.get("dataset_summary", {})
        st.success("Dataset loaded")
        st.caption(
            f"`{get_active_dataset_path().name}`\n\n"
            f"{summary.get('rows', len(st.session_state.dataset)):,} rows · "
            f"{summary.get('fraud_pct', 0)}% fraud"
        )
    else:
        st.warning("No dataset in data/")
    st.markdown("---")
    st.markdown("### About")
    st.caption(
        "University Data Science Project\n\n"
        "Fake Job Listing Detection\n"
        "ML + NLP Dashboard"
    )
    st.markdown("---")
    st.caption("© 2026 | Streamlit + Scikit-learn")

# Render selected page
PAGES[selection]()
