# Presentation: Fake Job Listing Detection System
## PowerPoint Slide Content (Copy to PPT)

---

## Slide 1: Title Slide

**Fake Job Listing Detection System**  
Using Machine Learning and NLP  

- University Data Science Project
- Your Name | Roll Number | Department
- Date: 2026

---

## Slide 2: Problem Statement

- Online job scams are increasing globally
- Fraudsters use fake postings to collect fees and personal data
- Manual detection is slow and inconsistent
- **Need:** Automated AI system to flag suspicious listings

---

## Slide 3: Project Objectives

1. Build ML models to classify real vs fake jobs
2. Apply NLP for text analysis (TF-IDF, cleaning, lemmatization)
3. Create interactive Streamlit dashboard
4. Detect scam indicators (fees, unrealistic pay, missing company info)
5. Provide confidence scores and risk warnings

---

## Slide 4: Dataset

**Source:** Kaggle Fake Job Postings  
- 17,880 job listings  
- 866 fraudulent (~4.8%)  
- 18 features: text + metadata  

**Target:** `fraudulent` (0 = Real, 1 = Fake)

*[Screenshot: Dataset Overview page table]*

---

## Slide 5: System Architecture

```
┌─────────────┐     ┌──────────────┐     ┌─────────────────┐
│  Streamlit  │────▶│   Backend    │────▶│  ML Models      │
│  Dashboard  │     │  Python/NLP  │     │  + TF-IDF       │
└─────────────┘     └──────────────┘     └─────────────────┘
                           │
                    ┌──────┴──────┐
                    │ Fraud Rules │
                    └─────────────┘
```

---

## Slide 6: Technology Stack

| Layer | Tools |
|-------|-------|
| GUI | Streamlit |
| Data | Pandas, NumPy |
| NLP | NLTK |
| ML | Scikit-learn |
| Viz | Matplotlib, Seaborn, WordCloud |

---

## Slide 7: Data Preprocessing Pipeline

1. Remove null values  
2. Text cleaning (lowercase, punctuation)  
3. Stopword removal  
4. Tokenization  
5. Lemmatization  
6. TF-IDF vectorization  

*[Screenshot: Preprocessing page demo]*

---

## Slide 8: Exploratory Data Analysis

- Fraud vs Genuine distribution (pie chart)
- Most common scam keywords (bar chart)
- Word clouds (fake vs real descriptions)
- Salary and remote job analysis

*[Screenshot: EDA page charts]*

---

## Slide 9: Machine Learning Models

| Algorithm | Type |
|-----------|------|
| Logistic Regression | Linear classifier |
| Naive Bayes | Probabilistic NLP |
| Random Forest | Ensemble |
| SVM | Maximum margin |

**Best model selected by F1-score**

*[Screenshot: Model comparison chart]*

---

## Slide 10: Model Evaluation

- **Metrics:** Accuracy, Precision, Recall, F1
- **Confusion Matrix:** True/False positives
- **Classification Report:** Per-class performance
- Stratified 80/20 train-test split

*[Screenshot: Confusion matrix]*

---

## Slide 11: Fraud Prediction Demo

**User inputs:**
- Job title, company, description, salary
- Advance payment (Yes/No)
- Payment type

**System outputs:**
- Prediction: Real / Fake
- Confidence %
- Risk level: Low / Medium / High
- Warning alerts

*[Screenshot: Prediction result card]*

---

## Slide 12: Scam Indicators Detected

| Indicator | Example |
|-----------|---------|
| Advance payment | Registration/training fee |
| Scam keywords | Western Union, wire transfer |
| Missing company | No profile or vague name |
| Unrealistic salary | $5000/week, no experience |
| Urgency tactics | "Act now", "limited slots" |

---

## Slide 13: Key Findings

- ~5% of listings are fraudulent (imbalanced data)
- No company logo → higher fraud rate
- Remote jobs → elevated fraud risk
- Text + metadata features improve accuracy
- Hybrid ML + rules = better user trust

---

## Slide 14: GUI Features

✅ Sidebar navigation  
✅ Dataset upload & viewer  
✅ Interactive charts  
✅ Model training interface  
✅ Live prediction form  
✅ Risk warning alerts  

*[Screenshot: Home dashboard]*

---

## Slide 15: Challenges & Solutions

| Challenge | Solution |
|-----------|----------|
| Class imbalance | `class_weight='balanced'`, stratified split |
| Missing salaries | Rule-based + text features |
| NLP complexity | Modular preprocessing pipeline |
| User trust | Explainable indicators + warnings |

---

## Slide 16: Future Enhancements

- BERT / transformer models
- REST API for job boards
- Browser extension integration
- Multi-language support
- Continuous model retraining

---

## Slide 17: Conclusion

- Built end-to-end fraud detection system
- Met all DS project requirements (GUI, ML, EDA, prediction, reports)
- Demonstrated practical value for job seekers
- **Recommendation:** Never pay upfront fees; verify employers independently

---

## Slide 18: Q&A

**Thank You!**

Contact: [Your Email]  
GitHub/Project: [Link if applicable]

---

## Demo Script (2–3 minutes)

1. Open app → **Home** — show stats  
2. **Dataset** — show fraud distribution charts  
3. **EDA** — word cloud and scam keywords  
4. **Model Training** — click train, show comparison  
5. **Prediction** — enter fake job with advance fee → show alert  
6. **Insights** — summarize conclusions  

---

## Screenshot Checklist for Submission

- [ ] Home page with statistics
- [ ] Dataset table and fraud pie chart
- [ ] Preprocessing step-by-step demo
- [ ] EDA word cloud and bar charts
- [ ] Model training comparison table
- [ ] Confusion matrix
- [ ] Fake job prediction with warning
- [ ] Genuine job prediction (green card)
