# Sample Outputs & Screenshots Guide

Use this document when capturing screenshots for your university submission.

## 1. Home Page

**What to capture:** Project title, objectives list, quick statistics cards (Total Listings, Fraudulent, Genuine, Fraud Rate).

**Expected values (sample dataset):**
- Total: 2,000
- Fraudulent: ~200
- Fraud Rate: ~10%

---

## 2. Dataset Overview

**What to capture:**
- Uploaded CSV confirmation message
- Dataset table (first rows)
- Metrics: Rows, Columns, Missing Values, Fraud Rate
- Missing values bar chart
- Fraud pie chart and bar chart

---

## 3. Data Preprocessing

**What to capture:**
- Preprocessing steps list
- Live demo with sample scam text showing:
  - After cleaning
  - After stopwords
  - Tokens
  - After lemmatization
- Processed dataset sample table

**Sample input text:**
```
URGENT HIRING! Work from home! Earn $5000/week!!!
Send registration fee via Western Union.
```

---

## 4. Exploratory Data Analysis

**What to capture:**
- Fraud vs Genuine pie chart
- Scam keywords bar chart
- Red word cloud (fraudulent jobs)
- Salary histogram (if data available)
- Remote job fraud rate chart

---

## 5. Model Training

**What to capture:**
- "Train All Models" button and success message
- Model comparison table (Accuracy, Precision, Recall, F1)
- Bar chart comparing all four models
- Confusion matrix for best model
- Classification report text

**Example output table:**

| Model | Accuracy | F1-Score |
|-------|----------|----------|
| Logistic Regression | 0.97+ | 0.80+ |
| Naive Bayes | 0.96+ | 0.75+ |
| Random Forest | 0.98+ | 0.85+ |
| SVM | 0.97+ | 0.82+ |

---

## 6. Fraud Prediction — Fake Job Example

**Form inputs:**

| Field | Value |
|-------|-------|
| Job Title | Work From Home - URGENT |
| Company Name | Confidential |
| Job Description | Immediate start! Earn $8000/week. Send $150 registration fee via Western Union. No experience needed. Act now - limited slots! |
| Salary | $8000/week |
| Advance Payment | Yes |
| Payment Type | Registration Fee |

**Expected output:**

```
Prediction: Fake Job Listing
Confidence Score: 85-99%
Risk Level: High
Warning: Advance payment request detected.
```

**Indicators to show:**
- Advance Payment [HIGH]
- Scam Keywords [HIGH]
- Urgency Tactics [MEDIUM]
- Missing company info [MEDIUM]

---

## 7. Fraud Prediction — Genuine Job Example

**Form inputs:**

| Field | Value |
|-------|-------|
| Job Title | Software Engineer |
| Company Name | TechCorp Inc. |
| Job Description | Established software company seeking qualified engineers. Bachelor's degree required. Apply through official careers portal. Competitive benefits. |
| Salary | $70,000 - $95,000 |
| Advance Payment | No |

**Expected output:**

```
Prediction: Genuine Job Listing
Confidence Score: 70-95%
Risk Level: Low
```

---

## 8. Results & Insights

**What to capture:**
- Best model metrics (4 cards)
- Key fraud patterns bullet list
- Dataset insights
- Conclusion paragraph
- Deliverables checklist

---

## How to Generate Screenshots

1. Run `python scripts/generate_sample_data.py`
2. Run `streamlit run app.py`
3. Train models on Model Training page
4. Use Windows Snipping Tool or `Win + Shift + S`
5. Save to `docs/screenshots/` folder (create manually)

---

## Command-Line Sample Output

```
> python scripts/generate_sample_data.py
Generated 2000 rows (200 fraudulent)
Saved to: data/sample_fake_job_postings.csv

> python scripts/train_model.py
Training on 2000 rows...
Best model: Random Forest
Artifacts saved to models/
```
