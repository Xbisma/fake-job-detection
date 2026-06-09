"""
Data loading and validation utilities for job posting datasets.
"""

from pathlib import Path
from typing import Optional, Tuple

import pandas as pd

from src.config import DEFAULT_DATASET_PATH, SAMPLE_DATASET_PATH, TARGET_COLUMN


def load_dataset(file_path: Optional[Path] = None) -> pd.DataFrame:
    """
    Load job postings dataset from CSV file.

    Args:
        file_path: Path to CSV. Uses default Kaggle path if None.

    Returns:
        DataFrame with job postings data.

    Raises:
        FileNotFoundError: If no dataset file exists at the given path.
    """
    path = Path(file_path) if file_path else DEFAULT_DATASET_PATH

    if not path.exists():
        if SAMPLE_DATASET_PATH.exists():
            path = SAMPLE_DATASET_PATH
        else:
            raise FileNotFoundError(
                f"Dataset not found at {path}. "
                "Download fake_job_postings.csv from Kaggle or run scripts/generate_sample_data.py"
            )

    df = pd.read_csv(path)
    return validate_dataset(df)


def load_uploaded_file(uploaded_file) -> pd.DataFrame:
    """
    Load dataset from Streamlit file uploader object.

    Args:
        uploaded_file: Streamlit UploadedFile object.

    Returns:
        Validated DataFrame.
    """
    if uploaded_file is None:
        raise ValueError("No file uploaded.")
    df = pd.read_csv(uploaded_file)
    return validate_dataset(df)


def validate_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate and normalize dataset columns.

    Args:
        df: Raw DataFrame from CSV.

    Returns:
        DataFrame with normalized column names and target column.
    """
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    # Support alternate target column names
    if TARGET_COLUMN not in df.columns:
        for alt in ("label", "is_fraudulent", "fake"):
            if alt in df.columns:
                df = df.rename(columns={alt: TARGET_COLUMN})
                break

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Dataset must contain '{TARGET_COLUMN}' column (0=real, 1=fake)."
        )

    # Ensure target is numeric (handles string labels from some exports)
    df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="coerce").astype("Int64")
    df = df.dropna(subset=[TARGET_COLUMN])
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

    return df


def get_active_dataset_path() -> Path:
    """Return the dataset file path that load_dataset() will use."""
    if DEFAULT_DATASET_PATH.exists():
        return DEFAULT_DATASET_PATH
    if SAMPLE_DATASET_PATH.exists():
        return SAMPLE_DATASET_PATH
    return DEFAULT_DATASET_PATH


def get_dataset_summary(df: pd.DataFrame) -> dict:
    """
    Compute summary statistics for dataset overview page.

    Args:
        df: Job postings DataFrame.

    Returns:
        Dictionary of summary metrics.
    """
    fraud_count = int(df[TARGET_COLUMN].sum()) if TARGET_COLUMN in df.columns else 0
    real_count = len(df) - fraud_count

    return {
        "rows": len(df),
        "columns": len(df.columns),
        "missing_total": int(df.isnull().sum().sum()),
        "fraud_count": fraud_count,
        "real_count": real_count,
        "fraud_pct": round(100 * fraud_count / max(len(df), 1), 2),
        "missing_by_column": df.isnull().sum().to_dict(),
    }


def ensure_data_directory() -> None:
    """Create data directory if it does not exist."""
    DEFAULT_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    Path(DEFAULT_DATASET_PATH.parent.parent / "models").mkdir(parents=True, exist_ok=True)
