"""
Text cleaning, NLP preprocessing, and feature engineering utilities.
"""

import re
import string
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder

from src.config import RANDOM_STATE, TARGET_COLUMN, TFIDF_MAX_FEATURES, TFIDF_NGRAM_RANGE

# NLTK resources - downloaded on first use
_NLTK_READY = False


def _ensure_nltk() -> None:
    """Download required NLTK data packages if missing."""
    global _NLTK_READY
    if _NLTK_READY:
        return
    import nltk # type: ignore

    packages = ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]
    for pkg in packages:
        try:
            nltk.data.find(f"tokenizers/{pkg}" if pkg.startswith("punkt") else f"corpora/{pkg}")
        except LookupError:
            try:
                nltk.download(pkg, quiet=True)
            except Exception:
                nltk.download(pkg.split("_")[0], quiet=True)
    _NLTK_READY = True


def clean_text(text: str) -> str:
    """
    Basic text cleaning: lowercase, remove URLs, emails, punctuation, extra spaces.

    Args:
        text: Raw text string.

    Returns:
        Cleaned text string.
    """
    if pd.isna(text) or text is None:
        return ""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"\S+@\S+", "", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def remove_stopwords(text: str) -> str:
    """
    Remove English stopwords from text.

    Args:
        text: Input text.

    Returns:
        Text without stopwords.
    """
    _ensure_nltk()
    from nltk.corpus import stopwords # type: ignore

    stops = set(stopwords.words("english"))
    words = text.split()
    return " ".join(w for w in words if w not in stops)


def tokenize_text(text: str) -> List[str]:
    """
    Tokenize text into word tokens.

    Args:
        text: Input text.

    Returns:
        List of tokens.
    """
    _ensure_nltk()
    from nltk.tokenize import word_tokenize # type: ignore

    return word_tokenize(text)


def lemmatize_text(text: str) -> str:
    """
    Lemmatize tokens using WordNet lemmatizer.

    Args:
        text: Input text.

    Returns:
        Lemmatized text as space-separated string.
    """
    _ensure_nltk()
    from nltk.stem import WordNetLemmatizer # type: ignore
    from nltk.tokenize import word_tokenize # type: ignore

    lemmatizer = WordNetLemmatizer()
    tokens = word_tokenize(text)
    return " ".join(lemmatizer.lemmatize(t) for t in tokens)


def stem_text(text: str) -> str:
    """
    Apply Porter stemming to text.

    Args:
        text: Input text.

    Returns:
        Stemmed text.
    """
    _ensure_nltk()
    from nltk.stem import PorterStemmer # type: ignore
    from nltk.tokenize import word_tokenize # type: ignore

    stemmer = PorterStemmer()
    tokens = word_tokenize(text)
    return " ".join(stemmer.stem(t) for t in tokens)


def full_preprocess_pipeline(text: str, use_lemmatization: bool = True) -> str:
    """
    Run complete NLP preprocessing pipeline on a single text.

    Steps: clean -> stopwords -> lemmatize/stem

    Args:
        text: Raw text.
        use_lemmatization: If True use lemmatization, else stemming.

    Returns:
        Fully processed text.
    """
    text = clean_text(text)
    if not text:
        return ""
    text = remove_stopwords(text)
    if use_lemmatization:
        text = lemmatize_text(text)
    else:
        text = stem_text(text)
    return text


def combine_text_fields(row: pd.Series, columns: Optional[List[str]] = None) -> str:
    """
    Combine multiple text columns from a job posting into one document.

    Args:
        row: DataFrame row.
        columns: Text columns to combine. Uses defaults if None.

    Returns:
        Combined text string.
    """
    if columns is None:
        columns = [
            "title",
            "location",
            "company_profile",
            "description",
            "requirements",
            "benefits",
            "employment_type",
            "required_experience",
            "required_education",
            "industry",
            "function",
            "department",
            "salary_range",
        ]
    parts = []
    for col in columns:
        if col in row.index and pd.notna(row[col]):
            parts.append(str(row[col]))
    return " ".join(parts)


def preprocess_dataframe(
    df: pd.DataFrame,
    apply_full_nlp: bool = True,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Preprocess entire dataset: handle nulls, combine text, NLP pipeline.

    Args:
        df: Raw DataFrame.
        apply_full_nlp: Whether to run full NLP pipeline (slower).

    Returns:
        Tuple of (processed DataFrame with 'processed_text' column, target Series).
    """
    df = df.copy()

    # Fill missing text fields
    text_cols = [
        "title",
        "location",
        "department",
        "salary_range",
        "company_profile",
        "description",
        "requirements",
        "benefits",
        "employment_type",
        "required_experience",
        "required_education",
        "industry",
        "function",
    ]
    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].fillna("")

    # Fill numeric/binary columns
    for col in ["telecommuting", "has_company_logo", "has_questions"]:
        if col in df.columns:
            df[col] = df[col].fillna(0).astype(int)

    # Remove rows with null target
    if TARGET_COLUMN in df.columns:
        df = df.dropna(subset=[TARGET_COLUMN])
        y = df[TARGET_COLUMN].astype(int)
    else:
        y = None

    # Combine and process text
    df["combined_text"] = df.apply(combine_text_fields, axis=1)

    if apply_full_nlp:
        df["processed_text"] = df["combined_text"].apply(
            lambda t: full_preprocess_pipeline(t, use_lemmatization=True)
        )
    else:
        df["processed_text"] = df["combined_text"].apply(clean_text)

    return df, y


def get_numeric_features(df: pd.DataFrame) -> np.ndarray:
    """
    Extract numeric/meta features for ML model.

    Args:
        df: Preprocessed DataFrame.

    Returns:
        NumPy array of numeric features.
    """
    numeric_cols = ["telecommuting", "has_company_logo", "has_questions"]
    available = [c for c in numeric_cols if c in df.columns]
    if not available:
        return np.zeros((len(df), 1))
    return df[available].values.astype(float)


def build_tfidf_vectorizer() -> TfidfVectorizer:
    """
    Create configured TF-IDF vectorizer.

    Returns:
        sklearn TfidfVectorizer instance.
    """
    return TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        stop_words="english",
        sublinear_tf=True,
        min_df=2,
    )


def encode_categorical_columns(
    df: pd.DataFrame, columns: List[str], encoders: Optional[dict] = None
) -> Tuple[pd.DataFrame, dict]:
    """
    Label-encode categorical columns.

    Args:
        df: DataFrame.
        columns: Columns to encode.
        encoders: Existing encoders for inference.

    Returns:
        DataFrame with encoded columns and encoder dict.
    """
    df = df.copy()
    if encoders is None:
        encoders = {}

    for col in columns:
        if col not in df.columns:
            continue
        if col not in encoders:
            le = LabelEncoder()
            df[col] = df[col].fillna("unknown").astype(str)
            df[f"{col}_encoded"] = le.fit_transform(df[col])
            encoders[col] = le
        else:
            le = encoders[col]
            df[col] = df[col].fillna("unknown").astype(str)

            def safe_transform(val: str) -> int:
                if val in le.classes_:
                    return int(le.transform([val])[0])
                return 0

            df[f"{col}_encoded"] = df[col].apply(safe_transform)

    return df, encoders
