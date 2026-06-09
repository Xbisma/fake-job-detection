"""
Data Cleaning & Preprocessing page module.
"""

import streamlit as st

from ui.utils import require_dataset
from src.preprocessing import (
    clean_text,
    full_preprocess_pipeline,
    lemmatize_text,
    preprocess_dataframe,
    remove_stopwords,
    stem_text,
    tokenize_text,
)


def render_preprocessing():
    """Render preprocessing demonstration page."""
    st.markdown('<p class="main-header">Data Cleaning & Preprocessing</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">NLP pipeline: cleaning, tokenization, lemmatization, TF-IDF</p>',
        unsafe_allow_html=True,
    )

    df = require_dataset()

    st.markdown("### Preprocessing Steps")
    steps = [
        "1. **Removing null values** — Fill or drop missing text and target fields",
        "2. **Text cleaning** — Lowercase, remove URLs, emails, punctuation",
        "3. **Removing stopwords** — Filter common English stopwords (NLTK)",
        "4. **Tokenization** — Split text into word tokens",
        "5. **Lemmatization / Stemming** — Reduce words to root forms",
        "6. **TF-IDF vectorization** — Convert text to numerical features for ML",
    ]
    for s in steps:
        st.markdown(s)

    with st.spinner("Running preprocessing pipeline on dataset..."):
        processed_df, y = preprocess_dataframe(df, apply_full_nlp=False)

    c1, c2, c3 = st.columns(3)
    c1.metric("Original Rows", len(df))
    c2.metric("After Cleaning", len(processed_df))
    c3.metric("Target Labels", len(y) if y is not None else 0)

    st.markdown("### Live Text Preprocessing Demo")
    sample_text = st.text_area(
        "Enter sample job description text:",
        value=(
            "URGENT HIRING! Work from home! Earn $5000/week!!! "
            "Send registration fee via Western Union. Contact: scam@email.com"
        ),
        height=120,
    )

    if sample_text:
        st.markdown("#### Step-by-Step Output")
        step1 = clean_text(sample_text)
        st.code(f"After cleaning:\n{step1}", language=None)

        step2 = remove_stopwords(step1)
        st.code(f"After stopword removal:\n{step2}", language=None)

        tokens = tokenize_text(step1)
        st.code(f"Tokens: {tokens[:30]}{'...' if len(tokens) > 30 else ''}", language=None)

        step3_lem = lemmatize_text(step2)
        st.code(f"After lemmatization:\n{step3_lem}", language=None)

        step3_stem = stem_text(step2)
        st.code(f"After stemming:\n{step3_stem}", language=None)

        final = full_preprocess_pipeline(sample_text)
        st.success(f"**Final processed text:** {final}")

    st.markdown("### Processed Dataset Sample")
    display_cols = ["title", "combined_text", "processed_text"]
    available = [c for c in display_cols if c in processed_df.columns]
    st.dataframe(
        processed_df[available].head(20),
        use_container_width=True,
        height=350,
    )

    st.markdown("### TF-IDF Vectorization")
    st.info(
        "TF-IDF (Term Frequency-Inverse Document Frequency) converts processed text into "
        "a sparse numerical matrix. This is performed during **Model Training** with "
        "max_features=5000 and n-gram range (1,2). The vectorizer is saved with the trained model."
    )

    from src.preprocessing import build_tfidf_vectorizer

    if st.button("Preview TF-IDF on 100 samples"):
        texts = processed_df["processed_text"].fillna("").head(100)
        vectorizer = build_tfidf_vectorizer()
        matrix = vectorizer.fit_transform(texts)
        st.write(f"**Matrix shape:** {matrix.shape[0]} documents × {matrix.shape[1]} features")
        st.write(f"**Vocabulary size:** {len(vectorizer.vocabulary_)}")
