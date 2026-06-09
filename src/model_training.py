"""
Machine learning model training, evaluation, and persistence.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from src.config import (
    METRICS_PATH,
    MODEL_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
    VECTORIZER_PATH,
)
from src.preprocessing import (
    build_tfidf_vectorizer,
    get_numeric_features,
    preprocess_dataframe,
)


def get_models() -> Dict[str, Any]:
    """
    Return dictionary of ML classifiers for comparison.

    Returns:
        Dict mapping model name to sklearn estimator.
    """
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
            class_weight="balanced",
            C=1.0,
        ),
        "Naive Bayes": MultinomialNB(alpha=0.1),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            class_weight="balanced",
            n_jobs=-1,
        ),
        "Support Vector Machine": LinearSVC(
            max_iter=2000,
            random_state=RANDOM_STATE,
            class_weight="balanced",
            dual="auto",
        ),
    }


def prepare_features(
    df: pd.DataFrame,
    vectorizer=None,
    fit_vectorizer: bool = True,
) -> Tuple[Any, np.ndarray, Any, pd.Series]:
    """
    Build TF-IDF + numeric feature matrix for training/inference.

    Args:
        df: Preprocessed DataFrame with 'processed_text'.
        vectorizer: Existing fitted vectorizer or None.
        fit_vectorizer: Whether to fit vectorizer on this data.

    Returns:
        X sparse matrix, y labels, fitted vectorizer, processed df.
    """
    processed_df, y = preprocess_dataframe(df, apply_full_nlp=False)

    if vectorizer is None:
        vectorizer = build_tfidf_vectorizer()

    texts = processed_df["processed_text"].fillna("").astype(str)

    if fit_vectorizer:
        X_text = vectorizer.fit_transform(texts)
    else:
        X_text = vectorizer.transform(texts)

    X_num = get_numeric_features(processed_df)
    if X_num.shape[1] > 0:
        X = hstack([X_text, csr_matrix(X_num)])
    else:
        X = X_text

    return X, y, vectorizer, processed_df


def train_all_models(
    df: pd.DataFrame,
    progress_callback=None,
) -> Dict[str, Any]:
    """
    Train and evaluate all ML models on dataset.

    Args:
        df: Raw job postings DataFrame.
        progress_callback: Optional callable(step, total, message).

    Returns:
        Dict with metrics, best model name, models dict, vectorizer, etc.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    X, y, vectorizer, _ = prepare_features(df, fit_vectorizer=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    models = get_models()
    results = {}
    total = len(models)

    for idx, (name, model) in enumerate(models.items()):
        if progress_callback:
            progress_callback(idx + 1, total, f"Training {name}...")

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        results[name] = {
            "model": model,
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
            "classification_report": classification_report(
                y_test, y_pred, target_names=["Real", "Fake"], zero_division=0
            ),
            "y_test": y_test.tolist(),
            "y_pred": y_pred.tolist(),
        }

    # Select best model by F1 score
    best_name = max(results, key=lambda k: results[k]["f1"])
    best_model = results[best_name]["model"]

    # Save artifacts
    joblib.dump(vectorizer, VECTORIZER_PATH)
    joblib.dump(best_model, MODEL_PATH)

    metrics_payload = {
        "results": {k: {kk: vv for kk, vv in v.items() if kk != "model"} for k, v in results.items()},
        "best_model": best_name,
        "train_size": X_train.shape[0],
        "test_size": X_test.shape[0],
    }
    joblib.dump(metrics_payload, METRICS_PATH)

    return {
        "results": results,
        "best_model_name": best_name,
        "best_model": best_model,
        "vectorizer": vectorizer,
        "metrics": metrics_payload,
        "X_test": X_test,
        "y_test": y_test,
    }


def load_trained_model() -> Tuple[Optional[Any], Optional[Any], Optional[dict]]:
    """
    Load saved vectorizer, model, and metrics from disk.

    Returns:
        Tuple of (model, vectorizer, metrics) or (None, None, None).
    """
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        return None, None, None

    try:
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)
        metrics = joblib.load(METRICS_PATH) if METRICS_PATH.exists() else None
        return model, vectorizer, metrics
    except Exception:
        return None, None, None


def build_feature_matrix_from_text(
    processed_text: str,
    numeric_features: np.ndarray,
    vectorizer,
) -> Any:
    """
    Build single-sample feature matrix for prediction.

    Args:
        processed_text: Preprocessed combined job text.
        numeric_features: Array of numeric meta features.
        vectorizer: Fitted TF-IDF vectorizer.

    Returns:
        Sparse feature matrix for one sample.
    """
    X_text = vectorizer.transform([processed_text])
    if numeric_features is not None and len(numeric_features) > 0:
        return hstack([X_text, csr_matrix(numeric_features.reshape(1, -1))])
    return X_text
