"""
Generate a sample fake job postings dataset for development and demo.

Mimics the Kaggle "Real or Fake? Fake Jobposting Prediction" schema.
For full accuracy, download the official dataset from Kaggle.
"""

import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import SAMPLE_DATASET_PATH

random.seed(42)
np.random.seed(42)

N_SAMPLES = 2000
N_FRAUD = 200

SCAM_PHRASES = [
    "Send registration fee via Western Union before starting.",
    "Urgent hiring! Limited slots available. Act now!",
    "Work from home. Earn $5000 per week. No experience needed.",
    "Pay training fee upfront. Guaranteed income.",
    "Immediate start. Wire transfer required for visa processing.",
    "Confidential company. Send bank details to apply.",
    "Easy money. Envelope stuffing. Pay starter kit fee.",
]

REAL_PHRASES = [
    "We are a established technology company seeking qualified candidates.",
    "Competitive salary and comprehensive benefits package included.",
    "Bachelor's degree required. Previous experience in similar role preferred.",
    "Apply through our official careers portal. Equal opportunity employer.",
    "On-site position with standard business hours. Background check required.",
]

TITLES_REAL = [
    "Software Engineer",
    "Marketing Manager",
    "Data Analyst",
    "HR Coordinator",
    "Accountant",
    "Nurse",
    "Teacher",
]
TITLES_FAKE = [
    "Work From Home Agent",
    "Data Entry Clerk - URGENT",
    "Mystery Shopper",
    "Personal Assistant - Immediate",
    "Package Processing Clerk",
]


def generate_row(job_id: int, is_fraud: int) -> dict:
    """Generate one synthetic job posting row."""
    if is_fraud:
        title = random.choice(TITLES_FAKE)
        desc = random.choice(SCAM_PHRASES) + " " + random.choice(SCAM_PHRASES)
        company = random.choice(["", "Confidential", "N/A", "Global Services LLC"])
        has_logo = 0
        salary = random.choice(["", "$100,000+", "$5000/week", "Negotiable"])
    else:
        title = random.choice(TITLES_REAL)
        desc = random.choice(REAL_PHRASES) + " " + random.choice(REAL_PHRASES)
        company = random.choice(
            [
                "TechCorp Inc. is a leading software company founded in 2005.",
                "HealthPlus provides medical services across the region.",
                "EduFirst Academy is an accredited educational institution.",
            ]
        )
        has_logo = random.choice([0, 1])
        salary = random.choice(["$40,000 - $60,000", "$70,000 - $90,000", ""])

    return {
        "job_id": job_id,
        "title": title,
        "location": random.choice(["US, NY", "US, CA", "US, TX", "Remote", ""]),
        "department": random.choice(["Engineering", "Sales", ""]),
        "salary_range": salary,
        "company_profile": company,
        "description": desc,
        "requirements": random.choice(["Bachelor degree", "2+ years experience", ""]),
        "benefits": random.choice(["Health insurance, 401k", "Paid time off", ""]),
        "telecommuting": random.choice([0, 1]) if is_fraud else random.choice([0, 0, 1]),
        "has_company_logo": has_logo,
        "has_questions": random.choice([0, 1]),
        "employment_type": random.choice(["Full-time", "Part-time", "Contract", ""]),
        "required_experience": random.choice(
            ["Entry level", "Mid-Senior level", "Associate", ""]
        ),
        "required_education": random.choice(
            ["Bachelor's Degree", "High School", ""]
        ),
        "industry": random.choice(["Technology", "Healthcare", "Education", "Other"]),
        "function": random.choice(["Engineering", "Marketing", "Administrative", ""]),
        "fraudulent": is_fraud,
    }


def main():
    """Generate and save sample CSV."""
    SAMPLE_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    fraud_ids = set(random.sample(range(N_SAMPLES), N_FRAUD))

    for i in range(N_SAMPLES):
        is_fraud = 1 if i in fraud_ids else 0
        rows.append(generate_row(i + 1, is_fraud))

    df = pd.DataFrame(rows)
    df.to_csv(SAMPLE_DATASET_PATH, index=False)
    print(f"Generated {len(df)} rows ({df['fraudulent'].sum()} fraudulent)")
    print(f"Saved to: {SAMPLE_DATASET_PATH}")


if __name__ == "__main__":
    main()
