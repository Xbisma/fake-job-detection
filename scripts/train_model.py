"""
Command-line script to train ML models and save artifacts.

Usage:
    python scripts/train_model.py
    python scripts/train_model.py --data data/fake_job_postings.csv
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import DEFAULT_DATASET_PATH, SAMPLE_DATASET_PATH
from src.data_loader import load_dataset
from src.model_training import train_all_models


def main():
    parser = argparse.ArgumentParser(description="Train fake job detection models")
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to CSV dataset (default: data/fake_job_postings.csv or sample)",
    )
    args = parser.parse_args()

    data_path = Path(args.data) if args.data else None
    if data_path and data_path.exists():
        df = load_dataset(data_path)
    elif DEFAULT_DATASET_PATH.exists():
        df = load_dataset(DEFAULT_DATASET_PATH)
    elif SAMPLE_DATASET_PATH.exists():
        print("Using sample dataset. For best results, use full Kaggle dataset.")
        df = load_dataset(SAMPLE_DATASET_PATH)
    else:
        print("No dataset found. Run: python scripts/generate_sample_data.py")
        sys.exit(1)

    print(f"Training on {len(df)} rows...")
    result = train_all_models(df)
    print(f"Best model: {result['best_model_name']}")
    print("Artifacts saved to models/")


if __name__ == "__main__":
    main()
