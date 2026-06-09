"""
Configuration constants for the Fake Job Listing Detection System.
"""

from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data paths
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DATASET_PATH = DATA_DIR / "fake_job_postings.csv"
SAMPLE_DATASET_PATH = DATA_DIR / "sample_fake_job_postings.csv"

# Model artifacts
MODELS_DIR = PROJECT_ROOT / "models"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"
MODEL_PATH = MODELS_DIR / "best_model.joblib"
METRICS_PATH = MODELS_DIR / "training_metrics.joblib"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoders.joblib"

# Target column name in Kaggle dataset
TARGET_COLUMN = "fraudulent"

# Expected dataset columns (Kaggle Fake Job Postings)
EXPECTED_COLUMNS = [
    "job_id",
    "title",
    "location",
    "department",
    "salary_range",
    "company_profile",
    "description",
    "requirements",
    "benefits",
    "telecommuting",
    "has_company_logo",
    "has_questions",
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function",
    "fraudulent",
]

# Scam-related keywords for rule-based detection
SCAM_KEYWORDS = [
    "wire transfer",
    "western union",
    "moneygram",
    "registration fee",
    "training fee",
    "security deposit",
    "visa fee",
    "advance payment",
    "upfront payment",
    "send money",
    "bank details",
    "work from home easy",
    "no experience needed",
    "earn thousands",
    "guaranteed income",
    "urgent hiring",
    "immediate start",
    "limited slots",
    "act now",
    "confidential",
    "pay fee",
    "processing fee",
    "starter kit",
    "envelope stuffing",
    "pyramid",
    "mlm",
    "multi level marketing",
]

# Payment types for user form
PAYMENT_TYPES = [
    "None",
    "Registration Fee",
    "Training Fee",
    "Security Deposit",
    "Visa Fee",
    "Other Advance Payment",
]

# ML settings
RANDOM_STATE = 42
TEST_SIZE = 0.2
TFIDF_MAX_FEATURES = 5000
TFIDF_NGRAM_RANGE = (1, 2)

# Model names for comparison
MODEL_NAMES = [
    "Logistic Regression",
    "Naive Bayes",
    "Random Forest",
    "Support Vector Machine",
]
