"""
Home page module for the Fake Job Detection dashboard.
"""

from pathlib import Path

import streamlit as st

from ui.utils import ensure_dataset_loaded, require_dataset


def render_home():
    """Render the Home page with introduction and quick stats."""
    st.markdown('<p class="main-header">Fake Job Listing Detection System</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">AI-Powered Fraud Detection using Machine Learning & NLP</p>',
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("### Project Introduction")
        st.write(
            """
            This system analyzes online job advertisements and predicts whether a listing is
            **genuine** or **fraudulent**. Recruitment scams often request advance payments,
            offer unrealistic salaries, hide company details, and use urgent hiring pressure.
            Our solution combines **Natural Language Processing (NLP)**, **TF-IDF feature extraction**,
            and **Machine Learning classifiers** to protect job seekers.
            """
        )

        st.markdown("### Objectives")
        objectives = [
            "Detect fake/fraudulent job postings using ML and NLP",
            "Identify scam indicators (advance fees, unrealistic pay, missing company info)",
            "Provide interactive data exploration and visualization",
            "Enable real-time job listing fraud prediction via user-friendly GUI",
            "Compare multiple ML algorithms and report performance metrics",
        ]
        for obj in objectives:
            st.markdown(f"- {obj}")

        st.markdown("### Key Features")
        features = [
            ("Dataset Management", "Upload, view, and analyze Kaggle fake job postings dataset"),
            ("Data Preprocessing", "Text cleaning, tokenization, lemmatization, TF-IDF"),
            ("EDA Dashboard", "Charts, word clouds, salary & fraud analysis"),
            ("ML Training", "Logistic Regression, Naive Bayes, Random Forest, SVM"),
            ("Live Prediction", "Form-based fraud detection with risk alerts"),
            ("Insights Report", "Patterns, scam keywords, and conclusions"),
        ]
        for title, desc in features:
            st.markdown(
                f'<div class="feature-box"><strong>{title}</strong><br>{desc}</div>',
                unsafe_allow_html=True,
            )

    with col2:
        st.markdown("### Quick Statistics")
        if ensure_dataset_loaded():
            df = require_dataset()
            summary = st.session_state.get("dataset_summary") or {}
            _metric_card("Total Listings", f"{summary.get('rows', len(df)):,}", "")
            _metric_card("Fraudulent", f"{summary.get('fraud_count', 0):,}", "metric-card-red")
            _metric_card("Genuine", f"{summary.get('real_count', 0):,}", "metric-card-green")
            _metric_card("Fraud Rate", f"{summary.get('fraud_pct', 0)}%", "metric-card-orange")
            source = st.session_state.get("dataset_source", "data/fake_job_postings.csv")
            st.caption(f"Source: `{Path(source).name}` · Kaggle Fake Job Postings")
        else:
            st.info("Add `fake_job_postings.csv` to the `data/` folder.")

        st.markdown("---")
        st.markdown("### Tech Stack")
        st.code(
            "Streamlit | Pandas | NumPy\n"
            "Scikit-learn | NLTK\n"
            "Matplotlib | Seaborn | WordCloud",
            language=None,
        )


def _metric_card(label: str, value, css_class: str = ""):
    """Render a styled metric card."""
    cls = f"metric-card {css_class}".strip()
    st.markdown(
        f'<div class="{cls}"><div style="font-size:0.9rem;opacity:0.9">{label}</div>'
        f'<div style="font-size:1.8rem;font-weight:700">{value}</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)
