# Fake Job Listing Detection System Using Machine Learning and NLP

A professional, interactive **Streamlit dashboard** for detecting fraudulent job postings using Natural Language Processing (NLP) and Machine Learning (ML).

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3+-orange.svg)

## Project Overview

This university Data Science project analyzes job advertisements and predicts whether listings are **Genuine** or **Fraudulent/Fake**. It detects suspicious indicators including:

- Advance payment requests (registration, training, visa fees)
- Unrealistic salaries
- Missing company details
- Scam-related keywords
- Urgent hiring pressure tactics

## Features

| Module | Description |
|--------|-------------|
| **Home** | Introduction, objectives, quick statistics |
| **Dataset Overview** | CSV upload, table view, missing values, fraud distribution |
| **Preprocessing** | Text cleaning, stopwords, tokenization, lemmatization, TF-IDF |
| **EDA** | Pie/bar charts, word clouds, salary & remote job analysis |
| **Model Training** | LR, Naive Bayes, Random Forest, SVM comparison |
| **Fraud Prediction** | Interactive form with risk alerts |
| **Results & Insights** | Performance metrics, patterns, conclusions |

## Tech Stack

- **Frontend:** Streamlit
- **Data:** Pandas, NumPy
- **ML:** Scikit-learn (TF-IDF, Logistic Regression, Naive Bayes, Random Forest, SVM)
- **NLP:** NLTK
- **Visualization:** Matplotlib, Seaborn, WordCloud

## Project Structure

```
project/
├── app.py                      # Main Streamlit application
├── requirements.txt
├── README.md
├── data/
│   ├── fake_job_postings.csv   # Kaggle dataset (user download)
│   └── sample_fake_job_postings.csv
├── models/                     # Saved model artifacts
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── fraud_indicators.py
│   ├── eda.py
│   ├── model_training.py
|   ├── trend_analysis.py
│   └── prediction.py
|    
├── ui/
│   ├── styles.py
│   └── page_*.py               # Streamlit page modules
├── scripts/
│   ├── generate_sample_data.py
│   └── train_model.py
└── docs/
    ├── PROJECT_REPORT.md
    └── PRESENTATION.md
```

## Installation

### 1. Clone or download the project

```bash
cd "d:\University Assignments\semster-6\Datascience\project"
```

### 2. Create virtual environment (recommended)

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download NLTK data (automatic on first run)

The app downloads NLTK packages automatically. To pre-download:

```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
```

## Dataset Setup

The project uses **`data/fake_job_postings.csv`** (Kaggle — 17,880 rows, 866 fraudulent).  
The app loads this file automatically on startup.

### Optional: Sample Dataset (if you remove the Kaggle file)

```bash
python scripts/generate_sample_data.py
```

This creates `data/sample_fake_job_postings.csv` with 2,000 synthetic rows.

## Running the Application

### Start Streamlit dashboard

```bash
streamlit run app.py
```

Open the URL shown in terminal (typically `http://localhost:8501`).

### Train models via command line

```bash
python scripts/train_model.py
```

Or use the **Model Training** page in the GUI.

## Deployment

### Streamlit Cloud

1. Push project to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect repository, set main file: `app.py`
4. Include `requirements.txt`

### Local network access

```bash
streamlit run app.py --server.address 0.0.0.0
```

## Usage Workflow

1. **Home** — Review project overview
2. **Dataset Overview** — Upload CSV or use bundled sample
3. **Data Preprocessing** — Explore NLP pipeline
4. **Exploratory Analysis** — View charts and word clouds
5. **Model Training** — Train and compare 4 ML algorithms
6. **Fraud Prediction** — Submit job details for live prediction
7. **Results & Insights** — Review findings and conclusions

## Example Prediction Output

```
Prediction: Fake Job Listing
Confidence Score: 94%
Risk Level: High
Warning: Advance payment request detected.
```

## Machine Learning Pipeline

1. **Text preprocessing** — Clean, tokenize, lemmatize job text fields
2. **Feature extraction** — TF-IDF (5000 features, 1-2 grams) + numeric meta-features
3. **Train/test split** — 80/20 stratified split
4. **Models** — Logistic Regression, Naive Bayes, Random Forest, Linear SVM
5. **Selection** — Best model by F1-score saved to `models/`
6. **Prediction** — ML + rule-based hybrid scoring

## Deliverables

| # | Deliverable | Location |
|---|-------------|----------|
| 1 | Source code | `src/`, `ui/`, `app.py` |
| 2 | Streamlit GUI | `app.py` |
| 3 | ML model | `models/` (after training) |
| 4 | Dataset scripts | `scripts/` |
| 5 | Requirements | `requirements.txt` |
| 6 | README | `README.md` |
| 7 | Project report | `docs/PROJECT_REPORT.md` |
| 8 | Presentation | `docs/PRESENTATION.md` |

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Dataset not found | Run `python scripts/generate_sample_data.py` |
| No trained model | Train via GUI or `python scripts/train_model.py` |
| NLTK errors | Run NLTK download commands above |
| Slow training | Use sample dataset or subset of Kaggle data |

## Authors

University Data Science Project — Semester 6

## License

Educational use only. Kaggle dataset subject to its own license terms.
