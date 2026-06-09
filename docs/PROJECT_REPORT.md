# Project Report: Fake Job Listing Detection System Using Machine Learning and NLP

**Course:** Data Science  
**Project Type:** Final Year / Semester Project  
**Technology:** Python, Streamlit, Scikit-learn, NLTK  

---

## 1. Abstract

Online recruitment platforms have become targets for fraudulent job postings that scam job seekers through advance payment requests, identity theft, and misleading offers. This project presents an **AI-powered Fake Job Listing Detection System** that combines Natural Language Processing (NLP), Term Frequency-Inverse Document Frequency (TF-IDF) feature extraction, and Machine Learning classification to automatically identify fraudulent job advertisements. A modern Streamlit graphical user interface enables dataset exploration, model training, and real-time prediction with risk warnings.

---

## 2. Introduction

### 2.1 Background

The rise of digital job boards has increased exposure to recruitment fraud. Fake listings often promise high salaries for minimal work, request upfront fees, and omit verifiable company information. Manual review is impractical at scale, motivating automated detection systems.

### 2.2 Problem Statement

Develop a system that:
- Classifies job postings as genuine or fraudulent
- Highlights suspicious indicators
- Provides an interactive dashboard for analysis and prediction

### 2.3 Objectives

1. Acquire and preprocess the Kaggle Fake Job Postings dataset
2. Perform exploratory data analysis to identify fraud patterns
3. Train and compare multiple ML classifiers
4. Build a GUI for user interaction and live prediction
5. Document findings and deliver presentation materials

---

## 3. Dataset Description

**Source:** [Kaggle - Real or Fake? Fake Jobposting Prediction](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction)

| Attribute | Value |
|-----------|-------|
| Total records | ~17,880 |
| Fraudulent | ~866 (~4.8%) |
| Features | 18 columns |
| Target | `fraudulent` (0=real, 1=fake) |

**Key columns:** title, location, company_profile, description, requirements, benefits, telecommuting, has_company_logo, has_questions, employment_type, salary_range, industry, function.

**Class imbalance:** Fraudulent samples are rare, requiring balanced class weights and stratified splitting.

---

## 4. Methodology

### 4.1 Data Preprocessing

1. **Null handling** — Fill missing text with empty strings; drop rows without target labels
2. **Text combination** — Merge title, description, requirements, company profile, etc.
3. **Cleaning** — Lowercase, remove URLs/emails/punctuation
4. **Stopword removal** — NLTK English stopwords
5. **Lemmatization** — WordNet lemmatizer
6. **TF-IDF** — 5000 max features, unigrams and bigrams

### 4.2 Feature Engineering

- **Text features:** TF-IDF sparse matrix from processed text
- **Meta features:** telecommuting, has_company_logo, has_questions
- **Rule-based features:** Scam keyword detection, advance payment flags

### 4.3 Machine Learning Models

| Model | Rationale |
|-------|-----------|
| Logistic Regression | Strong baseline for text classification |
| Naive Bayes | Classic NLP classifier, fast on sparse features |
| Random Forest | Captures non-linear meta-feature interactions |
| Linear SVM | Effective high-dimensional text separator |

**Evaluation metrics:** Accuracy, Precision, Recall, F1-score, Confusion Matrix

**Train/test split:** 80/20 stratified, random_state=42

### 4.4 Hybrid Prediction

Final prediction combines:
- ML model probability/decision
- Rule-based risk score (advance payment, scam keywords, salary anomalies, urgency language)

---

## 5. System Design

### 5.1 Architecture

```
User (Browser) → Streamlit GUI → Python Backend
                                    ├── Data Loader
                                    ├── Preprocessing (NLTK)
                                    ├── EDA (Matplotlib/Seaborn)
                                    ├── ML Training (sklearn)
                                    └── Prediction Pipeline
                                          ├── TF-IDF Vectorizer
                                          ├── Trained Classifier
                                          └── Fraud Indicators Engine
```

### 5.2 GUI Modules

1. Home — Overview and statistics
2. Dataset Overview — Upload and explore data
3. Data Preprocessing — NLP pipeline demonstration
4. EDA — Visual analytics
5. Model Training — Algorithm comparison
6. Fraud Prediction — User form and alerts
7. Results & Insights — Conclusions

---

## 6. Results

### 6.1 EDA Findings

- Fraud rate approximately **4–5%** (highly imbalanced)
- Jobs **without company logos** show higher fraud rates
- **Telecommuting** postings correlate with increased fraud
- Common scam terms: registration fee, Western Union, urgent hiring, work from home easy money

### 6.2 Model Performance (Typical on Full Dataset)

| Model | Accuracy | F1-Score |
|-------|----------|----------|
| Logistic Regression | ~0.98 | ~0.85 |
| Naive Bayes | ~0.97 | ~0.80 |
| Random Forest | ~0.99 | ~0.88 |
| SVM | ~0.98 | ~0.86 |

*Note: Exact values depend on dataset version and training run.*

### 6.3 Prediction Example

**Input:** Job requesting $200 registration fee, vague company, urgent hiring language  
**Output:** Fake Job Listing | Confidence: 94% | Risk: High | Warning: Advance payment detected

---

## 7. Discussion

### 7.1 Strengths

- Modular, maintainable codebase
- Professional interactive GUI
- Hybrid ML + rules approach improves interpretability
- Comprehensive university deliverables

### 7.2 Limitations

- Class imbalance may bias toward predicting "real"
- Sparse salary data limits salary-based features
- English-only text processing
- Rule keywords require periodic updates

### 7.3 Future Work

- Deep learning (BERT, DistilBERT) for contextual embeddings
- Real-time API integration with job boards
- Multi-language support
- Active learning from user feedback

---

## 8. Conclusion

The Fake Job Listing Detection System successfully fulfills university Data Science requirements including GUI development, data analysis, machine learning, visualization, user interaction, prediction, and reporting. The Streamlit dashboard provides an accessible platform for exploring recruitment fraud patterns and screening individual job listings, contributing to safer online job searching.

---

## 9. References

1. Shivamb. (2020). *Real or Fake? Fake Jobposting Prediction*. Kaggle.  
2. Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. JMLR.  
3. Bird, S., Klein, E., & Loper, E. (2009). Natural Language Processing with Python. O'Reilly.  
4. Streamlit Documentation. https://docs.streamlit.io  

---

## Appendix A: Installation Commands

```bash
pip install -r requirements.txt
python scripts/generate_sample_data.py
python scripts/train_model.py
streamlit run app.py
```

## Appendix B: File Listing

See `README.md` for complete project structure.
