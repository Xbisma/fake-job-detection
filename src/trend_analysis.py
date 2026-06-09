"""Trend analysis helpers for fake job listing datasets."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import TARGET_COLUMN

DEFAULT_DATASET_PATH = Path(__file__).resolve().parents[1] / "data" / "fake_job_postings.csv"


def load_and_clean_data(filepath: str | None = None) -> pd.DataFrame:
    """Load the CSV and fill missing values with a standard placeholder."""
    data_path = Path(filepath) if filepath else DEFAULT_DATASET_PATH
    df = pd.read_csv(data_path)
    df = df.fillna("Not Mentioned")
    return df


def _group_fraud_rate(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Aggregate fraud rate by a categorical column."""
    series = df[column].astype(str)
    grouped = (
        df.assign(_category=series)
        .groupby("_category", dropna=False)
        .agg(
            fraud_rate_pct=(TARGET_COLUMN, lambda values: (values.astype(int).mean() * 100)),
            fake_jobs=(TARGET_COLUMN, "sum"),
            total_jobs=(TARGET_COLUMN, "size"),
        )
        .reset_index()
        .rename(columns={"_category": column})
    )
    grouped["fraud_rate_pct"] = grouped["fraud_rate_pct"].round(2)
    grouped = grouped.sort_values(
        by=["fraud_rate_pct", "total_jobs"],
        ascending=[False, False],
    ).reset_index(drop=True)
    return grouped


def get_industry_fraud_rates(df: pd.DataFrame) -> pd.DataFrame:
    """Return fraud rate percentages by industry in descending order."""
    if "industry" not in df.columns:
        return pd.DataFrame()
    return _group_fraud_rate(df, "industry")


def get_location_fraud_rates(df: pd.DataFrame) -> pd.DataFrame:
    """Extract the country from the location and return top fraud rates."""
    if "location" not in df.columns:
        return pd.DataFrame()

    temp = df.copy()
    temp["country"] = (
        temp["location"]
        .astype(str)
        .str.replace("\\r|\\n", " ", regex=True)
        .str.replace("\\t", " ", regex=True)
        .str.split(",")
        .apply(lambda parts: parts[-1].strip() if parts else "Not Mentioned")
    )
    temp["country"] = temp["country"].replace({"nan": "Not Mentioned", "None": "Not Mentioned"})
    country_stats = _group_fraud_rate(temp, "country")
    return country_stats.head(15).reset_index(drop=True)


def get_experience_fraud_rates(df: pd.DataFrame) -> pd.DataFrame:
    """Return fraud rates by required experience level."""
    if "required_experience" not in df.columns:
        return pd.DataFrame()
    return _group_fraud_rate(df, "required_experience")


def get_salary_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Return fake vs real counts for salary mentioned versus not mentioned."""
    if "salary_range" not in df.columns:
        return pd.DataFrame()

    temp = df.copy()
    temp["salary_mentioned"] = temp["salary_range"].astype(str).ne("Not Mentioned")
    result = (
        temp.groupby([TARGET_COLUMN, "salary_mentioned"])
        .size()
        .reset_index(name="count")
        .sort_values([TARGET_COLUMN, "salary_mentioned"], ascending=[True, True])
        .reset_index(drop=True)
    )
    result["fraud_label"] = result[TARGET_COLUMN].map({0: "Real", 1: "Fake"})
    result["salary_status"] = result["salary_mentioned"].map({True: "Salary Mentioned", False: "Salary Not Mentioned"})
    return result[["fraud_label", "salary_status", "count"]]


def get_employment_type_fraud_rates(df: pd.DataFrame) -> pd.DataFrame:
    """Return fraud rates by employment type."""
    if "employment_type" not in df.columns:
        return pd.DataFrame()
    return _group_fraud_rate(df, "employment_type")


def get_overall_stats(df: pd.DataFrame) -> dict:
    """Return overall dataset fraud statistics."""
    total_jobs = int(len(df))
    total_fake = int(df[TARGET_COLUMN].astype(int).sum())
    total_real = total_jobs - total_fake
    overall_pct = round((total_fake / total_jobs) * 100, 2) if total_jobs else 0.0
    return {
        "total_jobs": total_jobs,
        "total_fake": total_fake,
        "total_real": total_real,
        "overall_fraud_percentage": overall_pct,
    }
