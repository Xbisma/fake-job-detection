"""Trend analysis page for the Fake Job Detection dashboard."""

from pathlib import Path
import sys

import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import get_active_dataset_path
from src.trend_analysis import (
    get_employment_type_fraud_rates,
    get_experience_fraud_rates,
    get_industry_fraud_rates,
    get_location_fraud_rates,
    get_overall_stats,
    get_salary_analysis,
    load_and_clean_data,
)
from ui.utils import require_dataset


def render_trends():
    """Render the job market trend analysis dashboard."""
    st.markdown('<p class="main-header">Job Market Trend Analysis</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Fraud patterns across industries, locations, salaries, experience, and employment types</p>',
        unsafe_allow_html=True,
    )

    df = require_dataset()
    cleaned_df = load_and_clean_data(str(get_active_dataset_path()))

    stats = get_overall_stats(cleaned_df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Jobs", f"{stats['total_jobs']:,}")
    c2.metric("Fake Jobs", f"{stats['total_fake']:,}")
    c3.metric("Real Jobs", f"{stats['total_real']:,}")
    c4.metric("Fraud Percentage", f"{stats['overall_fraud_percentage']:.2f}%")

    st.markdown("### Industry Fraud Rates")
    industry_df = get_industry_fraud_rates(cleaned_df)
    industry_fig = px.bar(
        industry_df.head(15),
        x="fraud_rate_pct",
        y="industry",
        orientation="h",
        color="fraud_rate_pct",
        color_continuous_scale="Reds",
        labels={"fraud_rate_pct": "Fraud Rate (%)", "industry": "Industry"},
        title="Top Industries by Fraud Rate",
    )
    industry_fig.update_layout(yaxis=dict(categoryorder="total ascending"))
    industry_fig.update_layout(coloraxis_showscale=False)
    st.plotly_chart(industry_fig, use_container_width=True)
    st.markdown(
        "**Insight:** Higher bars show industries where fraudulent job listings are more common, helping focus monitoring on the riskiest sectors."
    )

    st.markdown("### High-Risk Locations")
    location_df = get_location_fraud_rates(cleaned_df)
    location_fig = px.bar(
        location_df,
        x="fraud_rate_pct",
        y="country",
        orientation="h",
        color="fraud_rate_pct",
        color_continuous_scale="Reds",
        labels={"fraud_rate_pct": "Fraud Rate (%)", "country": "Country / Location"},
        title="Top 15 High-Risk Countries / Locations",
    )
    location_fig.update_layout(yaxis=dict(categoryorder="total ascending"))
    location_fig.update_layout(coloraxis_showscale=False)
    st.plotly_chart(location_fig, use_container_width=True)
    st.markdown(
        "**Insight:** These locations have the highest share of fake postings, which can guide region-specific fraud awareness efforts."
    )

    st.markdown("### Salary Mention Patterns")
    salary_df = get_salary_analysis(cleaned_df)
    salary_df["category"] = salary_df["fraud_label"] + " - " + salary_df["salary_status"]
    salary_fig = px.pie(
        salary_df,
        names="category",
        values="count",
        color="fraud_label",
        color_discrete_map={"Real": "#27ae60", "Fake": "#e74c3c"},
        title="Salary Mentioned vs Not Mentioned by Fraud Status",
    )
    salary_fig.update_traces(textposition="inside", textinfo="percent+label")
    st.plotly_chart(salary_fig, use_container_width=True)
    st.markdown(
        "**Insight:** The pie shows how many genuine and fraudulent listings mention salary, highlighting whether missing salary data is a fraud signal."
    )

    st.markdown("### Fraud Rate by Experience Level")
    experience_df = get_experience_fraud_rates(cleaned_df)
    experience_fig = px.bar(
        experience_df,
        x="required_experience",
        y="fraud_rate_pct",
        color="fraud_rate_pct",
        color_continuous_scale="Reds",
        labels={"required_experience": "Required Experience", "fraud_rate_pct": "Fraud Rate (%)"},
        title="Fraud Rate by Required Experience Level",
    )
    experience_fig.update_layout(xaxis_tickangle=-45)
    experience_fig.update_layout(coloraxis_showscale=False)
    st.plotly_chart(experience_fig, use_container_width=True)
    st.markdown(
        "**Insight:** This compares how fraud rates vary across experience requirements, which can reveal where scam listings concentrate."
    )

    st.markdown("### Fraud Rate by Employment Type")
    employment_df = get_employment_type_fraud_rates(cleaned_df)
    employment_fig = px.bar(
        employment_df,
        x="employment_type",
        y="fraud_rate_pct",
        color="fraud_rate_pct",
        color_continuous_scale="Reds",
        labels={"employment_type": "Employment Type", "fraud_rate_pct": "Fraud Rate (%)"},
        title="Fraud Rate by Employment Type",
    )
    employment_fig.update_layout(xaxis_tickangle=-45)
    employment_fig.update_layout(coloraxis_showscale=False)
    st.plotly_chart(employment_fig, use_container_width=True)
    st.markdown(
        "**Insight:** Employment type patterns show whether certain contract formats are more associated with fraudulent postings."
    )
