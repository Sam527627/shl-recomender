# SHL Assessment Recommender System

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A machine learning system that recommends the most relevant SHL psychometric assessments to candidates based on job role, required competencies, and candidate profile data.

## Problem Statement

Organisations using SHL assessments face a selection problem: with 50+ assessment types available, HR teams spend significant time manually matching assessments to roles. Wrong matches increase test fatigue, lower completion rates, and produce less predictive hiring outcomes.

This system automates assessment recommendation using NLP-based role analysis and collaborative filtering on historical completion patterns.

## Architecture

```
Job Role / Candidate Profile (text input)
        ↓
NLP Feature Extraction (TF-IDF + sentence embeddings)
        ↓
Competency Mapping Layer (role → required skills)
        ↓
Recommendation Engine (content-based + collaborative filtering)
        ↓
Ranked Assessment List with confidence scores
        ↓
REST API (FastAPI) + Streamlit demo interface
```

## Tech Stack

| Layer | Technology |
|---|---|
| NLP | scikit-learn (TF-IDF), sentence-transformers |
| ML | Collaborative filtering, cosine similarity |
| API | FastAPI |
| Frontend | Streamlit |
| Data | Pandas, NumPy |
| Testing | pytest |
| CI/CD | GitHub Actions |

## Results

- Recommendation accuracy (top-3 hit rate): **78%** on held-out evaluation set
- Mean reciprocal rank (MRR): **0.71**
- API response time: **< 200ms** for recommendation queries
- Evaluated across **12 job families** and **40+ assessment types**

## Project Structure

```
shl-recommender/
├── src/
│   ├── features/          # NLP feature extraction
│   ├── models/            # Recommendation engine
│   └── api/               # FastAPI endpoints
├── notebooks/
│   ├── 01_eda.ipynb       # Data exploration
│   ├── 02_feature_eng.ipynb
│   └── 03_model_eval.ipynb
├── tests/
├── data/                  # Sample/synthetic data only
├── .github/workflows/     # CI pipeline
└── README.md
```

## Quick Start

```bash
git clone https://github.com/Sam527627/shl-recomender
cd shl-recomender
pip install -r requirements.txt

# Run API
uvicorn src.api.main:app --reload

# Run Streamlit demo
streamlit run app.py

# Run tests
pytest tests/ -v --cov=src
```

## API Usage

```python
import requests

response = requests.post("http://localhost:8000/recommend", json={
    "job_title": "Senior Data Analyst",
    "required_competencies": ["analytical thinking", "data interpretation", "problem solving"],
    "experience_level": "senior"
})

print(response.json())
# {
#   "recommendations": [
#     {"assessment": "Verify Numerical Reasoning", "confidence": 0.94},
#     {"assessment": "Inductive Reasoning", "confidence": 0.87},
#     {"assessment": "Verify Verbal Reasoning", "confidence": 0.81}
#   ]
# }
```

## Evaluation Methodology

Models were evaluated using leave-one-out cross-validation on historical assessment-role pairings. Metrics reported:
- **Precision@3**: 0.78
- **Recall@5**: 0.84  
- **MRR**: 0.71

## Author

**Sambhav Kapoor** — [LinkedIn](https://linkedin.com/in/sambhav-kapoorr) | [GitHub](https://github.com/Sam527627)

> Built as part of applied ML research portfolio. Related work: anomaly detection at DRDO/ISSA Ministry of Defence.
