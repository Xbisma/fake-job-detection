"""
Fraud Prediction System page module.
"""

import streamlit as st

from src.config import PAYMENT_TYPES
from src.fraud_indicators import get_risk_color
from src.model_training import load_trained_model
from src.prediction import predict_job_listing


def render_predict():
    """Render live fraud prediction form."""
    st.markdown('<p class="main-header">Fraud Prediction System</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Analyze a job listing for fraud indicators in real-time</p>',
        unsafe_allow_html=True,
    )

    model, vectorizer, metrics = load_trained_model()
    if model is None:
        st.warning(
            "No trained model found. Go to **Model Training** and train models first, "
            "or run `python scripts/train_model.py`."
        )

    with st.form("prediction_form"):
        st.markdown("### Job Details")
        col1, col2 = st.columns(2)

        with col1:
            job_title = st.text_input("Job Title *", placeholder="e.g. Data Entry Clerk")
            company_name = st.text_input("Company Name *", placeholder="e.g. ABC Corp")
            salary = st.text_input("Salary Offered", placeholder="e.g. $50,000 - $70,000")
            location = st.text_input("Job Location", placeholder="e.g. New York, NY")
            employment_type = st.selectbox(
                "Employment Type",
                ["", "Full-time", "Part-time", "Contract", "Temporary", "Other"],
            )

        with col2:
            experience = st.selectbox(
                "Experience Required",
                ["", "Entry Level", "Mid Level", "Senior", "Executive", "Not Specified"],
            )
            benefits = st.text_area("Benefits Offered", height=80)
            contact = st.text_input("Contact Information", placeholder="email or phone")
            telecommuting = st.checkbox("Remote / Telecommuting")
            has_logo = st.checkbox("Company has logo on posting")

        job_description = st.text_area(
            "Job Description *",
            height=150,
            placeholder="Paste the full job description here...",
        )

        st.markdown("### Payment & Scam Indicators")
        col3, col4 = st.columns(2)
        with col3:
            advance_payment = st.radio(
                "Advance Payment Requested?",
                ["No", "Yes"],
                horizontal=True,
            )
        with col4:
            payment_type = st.selectbox("Payment Type (if any)", PAYMENT_TYPES)

        submitted = st.form_submit_button("Analyze Job Listing", type="primary", use_container_width=True)

    if submitted:
        if not job_title or not job_description:
            st.error("Job Title and Job Description are required.")
            return

        result = predict_job_listing(
            job_title=job_title,
            company_name=company_name or "",
            job_description=job_description,
            salary_offered=salary,
            job_location=location,
            employment_type=employment_type,
            experience_required=experience,
            benefits_offered=benefits,
            contact_information=contact,
            advance_payment=(advance_payment == "Yes"),
            payment_type=payment_type,
            telecommuting=1 if telecommuting else 0,
            has_company_logo=1 if has_logo else 0,
            has_questions=0,
            model=model,
            vectorizer=vectorizer,
        )

        _display_prediction_result(result)


def _display_prediction_result(result: dict):
    """Render prediction cards and warnings."""
    is_fake = result["prediction"] == 1
    card_class = "prediction-fake" if is_fake else "prediction-real"
    icon = "🚨" if is_fake else "✅"

    st.markdown(
        f'<div class="{card_class}">'
        f'<div style="font-size:2.5rem">{icon}</div>'
        f'<div style="font-size:1.5rem;font-weight:700">Prediction: {result["label"]}</div>'
        f'<div style="font-size:1.2rem;margin-top:0.5rem">Confidence Score: {result["confidence"]}%</div>'
        f'<div style="font-size:1rem;margin-top:0.25rem">Risk Level: {result["risk_level"]}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )

    # Risk gauge
    risk_color = get_risk_color(result["risk_level"])
    st.markdown(
        f'<div style="background:#f8f9fa;padding:1rem;border-radius:8px;border-left:5px solid {risk_color}">'
        f'<strong>Rule-Based Risk Score:</strong> {result["risk_score"]}/100</div>',
        unsafe_allow_html=True,
    )

    if result["warnings"]:
        st.markdown("### ⚠️ Warnings")
        for w in result["warnings"]:
            st.markdown(f'<div class="danger-box">⚠️ {w}</div>', unsafe_allow_html=True)

    if result["indicators"]:
        st.markdown("### Suspicious Indicators")
        for ind in result["indicators"]:
            severity = ind.get("severity", "low").upper()
            st.markdown(
                f"**{ind.get('type', 'Indicator')}** [{severity}]: {ind.get('message', '')}"
            )
    else:
        st.success("No major suspicious indicators detected by rule engine.")

    if result.get("scam_keywords"):
        st.markdown("### Scam Keywords Detected")
        st.write(", ".join(result["scam_keywords"]))

    if not result.get("ml_available"):
        st.info("ML model not loaded — prediction based on rule-based analysis. Train models for ML predictions.")

    # Example output reference
    with st.expander("Example Output Format"):
        st.code(
            "Prediction: Fake Job Listing\n"
            "Confidence Score: 94%\n"
            "Risk Level: High\n"
            "Warning: Advance payment request detected.",
            language=None,
        )
