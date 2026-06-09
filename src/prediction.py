"""
Prediction pipeline combining ML model and rule-based fraud analysis.
"""

from typing import Any, Dict, Optional

import numpy as np

from src.fraud_indicators import analyze_job_posting
from src.model_training import build_feature_matrix_from_text, load_trained_model
from src.preprocessing import clean_text, full_preprocess_pipeline


def predict_job_listing(
    job_title: str,
    company_name: str,
    job_description: str,
    salary_offered: str = "",
    job_location: str = "",
    employment_type: str = "",
    experience_required: str = "",
    benefits_offered: str = "",
    contact_information: str = "",
    advance_payment: bool = False,
    payment_type: str = "None",
    telecommuting: int = 0,
    has_company_logo: int = 0,
    has_questions: int = 0,
    model=None,
    vectorizer=None,
) -> Dict[str, Any]:
    """
    Predict whether a job listing is real or fake.

    Combines ML prediction with rule-based fraud indicators.

    Args:
        All job form fields and optional pre-loaded model/vectorizer.

    Returns:
        Prediction result dict with label, confidence, risk, warnings.
    """
    if model is None or vectorizer is None:
        model, vectorizer, _ = load_trained_model()

    # Rule-based analysis
    rule_analysis = analyze_job_posting(
        job_title=job_title,
        company_name=company_name,
        description=job_description,
        salary=salary_offered,
        location=job_location,
        benefits=benefits_offered,
        contact_info=contact_information,
        advance_payment=advance_payment,
        payment_type=payment_type,
        company_profile=company_name,
    )

    combined_text = " ".join(
        filter(
            None,
            [
                job_title,
                company_name,
                job_description,
                salary_offered,
                job_location,
                employment_type,
                experience_required,
                benefits_offered,
            ],
        )
    )
    processed_text = full_preprocess_pipeline(combined_text)

    ml_prediction = 0
    ml_confidence = 0.5
    ml_available = model is not None and vectorizer is not None

    if ml_available:
        numeric_features = np.array(
            [telecommuting, has_company_logo, has_questions], dtype=float
        )
        try:
            X = build_feature_matrix_from_text(
                processed_text, numeric_features, vectorizer
            )
            ml_prediction = int(model.predict(X)[0])

            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(X)[0]
                ml_confidence = float(max(proba))
            elif hasattr(model, "decision_function"):
                decision = model.decision_function(X)[0]
                # Sigmoid-like mapping for confidence
                ml_confidence = float(1 / (1 + np.exp(-abs(decision))))
                ml_confidence = min(0.99, max(0.51, ml_confidence))
            else:
                ml_confidence = 0.75
        except Exception:
            ml_available = False

    # Blend ML with rule-based score when advance payment or high rule risk
    rule_risk = rule_analysis["risk_score"]
    if rule_risk >= 50:
        final_prediction = 1
        confidence = max(ml_confidence, rule_risk / 100) if ml_available else rule_risk / 100
    elif ml_available:
        final_prediction = ml_prediction
        confidence = ml_confidence
        # Boost confidence if rules agree
        if (ml_prediction == 1 and rule_risk >= 30) or (ml_prediction == 0 and rule_risk < 20):
            confidence = min(0.99, confidence + 0.05)
    else:
        # Fallback: rules only
        final_prediction = 1 if rule_risk >= 40 else 0
        confidence = rule_risk / 100 if final_prediction == 1 else 1 - rule_risk / 100

    label = "Fake Job Listing" if final_prediction == 1 else "Genuine Job Listing"

    # Final risk level
    if final_prediction == 1:
        if confidence >= 0.8 or rule_risk >= 60:
            risk_level = "High"
        elif confidence >= 0.6 or rule_risk >= 30:
            risk_level = "Medium"
        else:
            risk_level = "Low"
    else:
        risk_level = rule_analysis["risk_level"] if rule_risk >= 30 else "Low"

    warnings = []
    if advance_payment:
        warnings.append("Advance payment request detected.")
    for ind in rule_analysis["indicators"]:
        if ind.get("severity") == "high":
            warnings.append(ind["message"])

    return {
        "prediction": final_prediction,
        "label": label,
        "confidence": round(confidence * 100, 1),
        "risk_level": risk_level,
        "risk_score": rule_risk,
        "indicators": rule_analysis["indicators"],
        "scam_keywords": rule_analysis.get("scam_keywords", []),
        "warnings": warnings,
        "ml_available": ml_available,
        "ml_prediction": ml_prediction,
        "rule_analysis": rule_analysis,
    }
