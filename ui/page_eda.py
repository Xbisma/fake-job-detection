"""
Exploratory Data Analysis page module.
"""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from src.config import TARGET_COLUMN
from ui.utils import require_dataset
from src.eda import (
    extract_top_scam_words,
    generate_wordcloud,
    get_industry_fraud_rate,
    get_remote_job_stats,
    get_salary_analysis,
    plot_fraud_bar,
    plot_fraud_pie,
)


def render_eda():
    """Render EDA page with charts and word clouds."""
    st.markdown('<p class="main-header">Exploratory Data Analysis</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Visual insights into fraud patterns and job posting characteristics</p>',
        unsafe_allow_html=True,
    )

    df = require_dataset()

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Distribution", "Scam Words & Word Cloud", "Salary Analysis", "Remote & Meta Features"]
    )

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            st.pyplot(plot_fraud_pie(df))
        with col2:
            st.pyplot(plot_fraud_bar(df))

        if "employment_type" in df.columns:
            st.markdown("#### Employment Type Distribution")
            emp = df["employment_type"].fillna("Unknown").value_counts().head(10)
            fig, ax = plt.subplots(figsize=(10, 5))
            sns.barplot(x=emp.values, y=emp.index, palette="viridis", ax=ax)
            ax.set_title("Top Employment Types")
            ax.set_xlabel("Count")
            st.pyplot(fig)

        if "required_experience" in df.columns:
            st.markdown("#### Experience Level Histogram")
            exp = df["required_experience"].fillna("Not Specified")
            fig, ax = plt.subplots(figsize=(10, 5))
            exp.value_counts().plot(kind="bar", ax=ax, color="#667eea")
            ax.set_title("Required Experience Distribution")
            ax.tick_params(axis="x", rotation=45)
            plt.tight_layout()
            st.pyplot(fig)

    with tab2:
        st.markdown("#### Most Common Scam Keywords (Fraudulent Posts)")
        top_words = extract_top_scam_words(df, top_n=15)
        if top_words:
            words_df = pd.DataFrame(top_words, columns=["Keyword", "Count"])
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.barplot(data=words_df, y="Keyword", x="Count", palette="Reds_r", ax=ax)
            ax.set_title("Top Scam-Related Keywords in Fake Listings")
            st.pyplot(fig)
            st.dataframe(words_df, use_container_width=True)
        else:
            st.info("No predefined scam keywords matched. Try with full Kaggle dataset.")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### Fraudulent Jobs Word Cloud")
            fig = generate_wordcloud(df, fraudulent_only=True)
            if fig:
                st.pyplot(fig)
            else:
                st.warning("Could not generate word cloud.")
        with col2:
            st.markdown("#### Genuine Jobs Word Cloud")
            fig = generate_wordcloud(df, fraudulent_only=False)
            if fig:
                st.pyplot(fig)

    with tab3:
        st.markdown("#### Salary Analysis")
        salary_df = get_salary_analysis(df)
        if len(salary_df) > 0:
            fig, ax = plt.subplots(figsize=(10, 5))
            for label, color, name in [(0, "#27ae60", "Genuine"), (1, "#e74c3c", "Fraudulent")]:
                subset = salary_df[salary_df[TARGET_COLUMN] == label]["max_salary"]
                if len(subset) > 0:
                    ax.hist(subset, bins=30, alpha=0.6, label=name, color=color)
            ax.set_xlabel("Max Salary ($)")
            ax.set_ylabel("Frequency")
            ax.set_title("Salary Distribution: Genuine vs Fraudulent")
            ax.legend()
            st.pyplot(fig)
        else:
            st.info("Insufficient salary data in dataset (salary_range field often sparse).")

    with tab4:
        st.markdown("#### Remote Job (Telecommuting) Analysis")
        remote = get_remote_job_stats(df)
        if len(remote) > 0:
            remote["label"] = remote["telecommuting"].map({0: "On-site", 1: "Remote"})
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.barplot(data=remote, x="label", y="fraud_rate", palette="coolwarm", ax=ax)
            ax.set_ylabel("Fraud Rate")
            ax.set_title("Fraud Rate: Remote vs On-site Jobs")
            ax.set_ylim(0, max(0.1, remote["fraud_rate"].max() * 1.2))
            st.pyplot(fig)
            st.dataframe(remote, use_container_width=True)

        industry = get_industry_fraud_rate(df)
        if len(industry) > 0:
            st.markdown("#### Top Industries by Fraud Rate")
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.barplot(data=industry, y="industry", x="fraud_rate", palette="Oranges_r", ax=ax)
            ax.set_title("Industries with Highest Fraud Rates (min 20 postings)")
            st.pyplot(fig)
