"""
Results & Insights page module.
"""

import pandas as pd
import streamlit as st

from src.eda import extract_top_scam_words
from src.model_training import load_trained_model
from ui.utils import require_dataset


def render_insights():
    """Render final insights and conclusions page."""
    st.markdown('<p class="main-header">Results & Insights</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Key findings, fraud patterns, and project conclusions</p>',
        unsafe_allow_html=True,
    )

    df = require_dataset()
    _, _, metrics = load_trained_model()

    st.markdown("### Final Model Performance")
    if metrics and metrics.get("results"):
        best = metrics.get("best_model", "Unknown")
        best_metrics = metrics["results"].get(best, {})
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Best Model", best)
        c2.metric("Accuracy", f"{best_metrics.get('accuracy', 0):.2%}")
        c3.metric("F1-Score", f"{best_metrics.get('f1', 0):.2%}")
        c4.metric("Recall", f"{best_metrics.get('recall', 0):.2%}")

        st.markdown("#### All Models Summary")
        summary = pd.DataFrame(
            {
                name: {
                    "Accuracy": f"{m['accuracy']:.4f}",
                    "Precision": f"{m['precision']:.4f}",
                    "Recall": f"{m['recall']:.4f}",
                    "F1": f"{m['f1']:.4f}",
                }
                for name, m in metrics["results"].items()
            }
        ).T
        st.dataframe(summary, use_container_width=True)
    else:
        st.info("Train models on the Model Training page to see performance metrics.")

    st.markdown("### Key Fraud Patterns")
    patterns = [
        "**Missing company information** — Fake listings often lack company profile or use vague names.",
        "**No company logo** — Fraudulent posts frequently omit logos (`has_company_logo=0`).",
        "**Telecommuting jobs** — Remote/work-from-home roles show higher fraud rates in the dataset.",
        "**Sparse salary data** — Many fake jobs omit salary or list unrealistic ranges.",
        "**Scam language** — Words like 'registration fee', 'Western Union', 'urgent hiring' appear in fake posts.",
        "**Advance payment requests** — Any upfront fee (training, visa, security deposit) is a major red flag.",
    ]
    for p in patterns:
        st.markdown(f"- {p}")

    if df is not None:
        st.markdown("### Dataset Insights")
        fraud_rate = df["fraudulent"].mean() * 100
        st.write(f"- Dataset contains **{len(df):,}** job postings")
        st.write(f"- Approximately **{fraud_rate:.2f}%** are labeled fraudulent")
        st.write(f"- Only **{df['fraudulent'].sum():,}** fake listings — highly imbalanced class problem")

        if "has_company_logo" in df.columns:
            logo_fraud = df.groupby("has_company_logo")["fraudulent"].mean()
            st.write(
                f"- Jobs **without** company logo: "
                f"{logo_fraud.get(0, 0)*100:.1f}% fraud rate vs "
                f"{logo_fraud.get(1, 0)*100:.1f}% with logo"
            )

        top_scam = extract_top_scam_words(df, top_n=10)
        if top_scam:
            st.markdown("### Most Common Scam Indicators (Keywords)")
            for word, count in top_scam:
                st.write(f"- **{word}**: found in {count} fraudulent postings")

    st.markdown("### Conclusion")
    st.write(
        """
        The **Fake Job Listing Detection System** successfully combines NLP-based text analysis
        with machine learning classifiers to identify fraudulent recruitment advertisements.
        TF-IDF vectorization captures linguistic patterns in job descriptions, while meta-features
        (company logo, telecommuting, screening questions) improve detection accuracy.

        The hybrid approach — ML prediction plus rule-based scam indicators (advance payments,
        unrealistic salaries, urgency tactics) — provides actionable risk assessments for job seekers.
        For production use, retrain on the full Kaggle dataset and periodically update scam keyword lists.

        **Recommendations:**
        - Never pay upfront fees for job applications
        - Verify company identity through official websites
        - Be skeptical of unrealistic salaries and urgent hiring language
        - Use this tool as a screening aid, not sole decision factor
        """
    )

    st.markdown("### Project Deliverables Checklist")
    deliverables = [
        ("Complete source code", "✅"),
        ("Streamlit GUI application", "✅"),
        ("Trained ML model (joblib)", "Train via Model Training page"),
        ("Dataset handling scripts", "✅"),
        ("requirements.txt", "✅"),
        ("README & deployment guide", "✅"),
        ("Project report", "docs/PROJECT_REPORT.md"),
        ("Presentation content", "docs/PRESENTATION.md"),
    ]
    for item, status in deliverables:
        st.write(f"- {item}: {status}")
