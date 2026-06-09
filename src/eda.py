"""
Exploratory Data Analysis helpers and chart data preparation.
"""

from collections import Counter
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from wordcloud import WordCloud

from src.config import TARGET_COLUMN
from src.fraud_indicators import detect_scam_keywords
from src.fraud_indicators import parse_salary_value
from src.preprocessing import clean_text


def get_fraud_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """
    Get fraud vs real job counts for pie/bar charts.

    Args:
        df: Dataset with fraudulent column.

    Returns:
        DataFrame with label and count columns.
    """
    counts = df[TARGET_COLUMN].value_counts().sort_index()
    labels = ["Genuine", "Fraudulent"]
    return pd.DataFrame(
        {"label": labels, "count": [counts.get(0, 0), counts.get(1, 0)]}
    )


def get_employment_type_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Employment type counts by fraud status."""
    if "employment_type" not in df.columns:
        return pd.DataFrame()
    temp = df.copy()
    temp["employment_type"] = temp["employment_type"].fillna("Unknown")
    return (
        temp.groupby(["employment_type", TARGET_COLUMN])
        .size()
        .reset_index(name="count")
    )


def get_remote_job_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Telecommuting vs fraud rate."""
    if "telecommuting" not in df.columns:
        return pd.DataFrame()
    return (
        df.groupby("telecommuting")[TARGET_COLUMN]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={"mean": "fraud_rate", "count": "total"})
    )


def get_logo_questions_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Company logo and screening questions vs fraud."""
    rows = []
    for col, label in [
        ("has_company_logo", "Has Company Logo"),
        ("has_questions", "Has Screening Questions"),
    ]:
        if col in df.columns:
            grp = df.groupby(col)[TARGET_COLUMN].mean().reset_index()
            grp["feature"] = label
            grp = grp.rename(columns={col: "value", TARGET_COLUMN: "fraud_rate"})
            rows.append(grp)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def extract_top_scam_words(df: pd.DataFrame, top_n: int = 15) -> List[tuple]:
    """
    Find most common scam keywords in fraudulent postings.

    Args:
        df: Full dataset.
        top_n: Number of top words to return.

    Returns:
        List of (keyword, count) tuples.
    """
    fraud_df = df[df[TARGET_COLUMN] == 1]
    all_keywords = []

    text_cols = ["description", "requirements", "title", "company_profile"]
    for _, row in fraud_df.iterrows():
        text = " ".join(
            str(row[c]) for c in text_cols if c in row.index and pd.notna(row[c])
        )
        all_keywords.extend(detect_scam_keywords(text))

    return Counter(all_keywords).most_common(top_n)


def get_salary_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse salaries and compare fraud vs real distributions.

    Args:
        df: Dataset with salary_range column.

    Returns:
        DataFrame with max_salary and fraudulent columns.
    """
    if "salary_range" not in df.columns:
        return pd.DataFrame()

    records = []
    for _, row in df.iterrows():
        _, max_sal = parse_salary_value(str(row.get("salary_range", "")))
        if max_sal > 0:
            records.append(
                {"max_salary": max_sal, TARGET_COLUMN: row[TARGET_COLUMN]}
            )

    return pd.DataFrame(records)


def generate_wordcloud(
    df: pd.DataFrame,
    fraudulent_only: bool = True,
    figsize: tuple = (10, 5),
) -> Optional[plt.Figure]:
    """
    Generate word cloud from job descriptions.

    Args:
        df: Dataset.
        fraudulent_only: If True, use only fake jobs.
        figsize: Figure size.

    Returns:
        Matplotlib figure or None.
    """
    subset = df[df[TARGET_COLUMN] == 1] if fraudulent_only else df
    if "description" not in subset.columns or len(subset) == 0:
        return None

    text = " ".join(
        clean_text(str(d)) for d in subset["description"].dropna().head(500)
    )
    if not text.strip():
        return None

    wc = WordCloud(
        width=800,
        height=400,
        background_color="white",
        colormap="Reds" if fraudulent_only else "Blues",
        max_words=100,
    ).generate(text)

    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    title = "Fraudulent Job Descriptions" if fraudulent_only else "All Job Descriptions"
    ax.set_title(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    return fig


def plot_fraud_pie(df: pd.DataFrame) -> plt.Figure:
    """Create pie chart of fraud distribution."""
    dist = get_fraud_distribution(df)
    fig, ax = plt.subplots(figsize=(6, 6))
    colors = ["#27ae60", "#e74c3c"]
    ax.pie(
        dist["count"],
        labels=dist["label"],
        autopct="%1.1f%%",
        colors=colors,
        startangle=90,
        explode=(0, 0.05),
    )
    ax.set_title("Fraud vs Genuine Job Distribution", fontweight="bold")
    return fig


def plot_fraud_bar(df: pd.DataFrame) -> plt.Figure:
    """Create bar chart of fraud counts."""
    dist = get_fraud_distribution(df)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=dist, x="label", y="count", palette=["#27ae60", "#e74c3c"], ax=ax)
    ax.set_title("Job Listing Count by Category", fontweight="bold")
    ax.set_ylabel("Count")
    return fig


def get_missing_values_chart(df: pd.DataFrame) -> plt.Figure:
    """Bar chart of missing values per column."""
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(10, 6))
    if len(missing) == 0:
        ax.text(0.5, 0.5, "No missing values", ha="center", va="center", fontsize=14)
        ax.set_title("Missing Values Analysis")
    else:
        missing.plot(kind="barh", ax=ax, color="#3498db")
        ax.set_title("Missing Values per Column", fontweight="bold")
        ax.set_xlabel("Count")
    plt.tight_layout()
    return fig


def get_industry_fraud_rate(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Top industries by fraud rate."""
    if "industry" not in df.columns:
        return pd.DataFrame()
    temp = df.copy()
    temp["industry"] = temp["industry"].fillna("Unknown")
    stats = (
        temp.groupby("industry")
        .agg(fraud_rate=(TARGET_COLUMN, "mean"), count=(TARGET_COLUMN, "count"))
        .reset_index()
    )
    stats = stats[stats["count"] >= 20].sort_values("fraud_rate", ascending=False)
    return stats.head(top_n)
