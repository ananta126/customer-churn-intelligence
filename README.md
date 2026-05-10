# Customer Churn Intelligence Platform

An end-to-end data project that combines data engineering, analytics, machine learning, an API, and a dashboard to predict customer churn and recommend retention actions.

This repo is designed as a resume-ready learning project for someone moving from data analysis or data engineering toward data science and AI.

## What This Project Shows

- Data generation and ingestion with Python
- Feature engineering from business signals
- Machine learning model training with scikit-learn
- Customer risk segmentation
- Business-facing retention recommendations
- FastAPI endpoint for real-time scoring
- Streamlit dashboard for analytics
- Automated tests and GitHub Actions CI

## Business Problem

Subscription companies lose revenue when customers churn. The goal of this project is to identify customers who are likely to churn, understand the drivers of that risk, and suggest practical retention actions.

## Project Structure

```text
.
├── dashboard/                 # Streamlit dashboard
├── data/                      # Local raw and processed data outputs
├── docs/                      # Learning notes and project documentation
├── models/                    # Trained model artifacts
├── scripts/                   # Commands for running workflows
├── src/churn_intelligence/    # Reusable Python package
├── tests/                     # Automated tests
├── requirements.txt
└── README.md
```

## Quick Start

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

Run the training pipeline:

```powershell
python scripts/run_pipeline.py
```

Run tests:

```powershell
pytest
```

Launch the dashboard:

```powershell
streamlit run dashboard/app.py
```

Launch the API:

```powershell
uvicorn churn_intelligence.api:app --reload --app-dir src
```

Then open:

- Dashboard: `http://localhost:8501`
- API docs: `http://localhost:8000/docs`

## Machine Learning Workflow

1. Generate synthetic customer data.
2. Build features that represent customer engagement, value, and friction.
3. Train a Random Forest churn classifier.
4. Evaluate the model with accuracy, precision, recall, and ROC AUC.
5. Score customers with churn probabilities.
6. Convert probabilities into low, medium, and high risk segments.
7. Recommend retention actions using interpretable business rules.

## Example Resume Bullet

**Customer Churn Intelligence Platform | Python, pandas, scikit-learn, FastAPI, Streamlit**  
Built an end-to-end machine learning project that generates customer data, engineers predictive features, trains a churn model, serves predictions through an API, and visualizes retention opportunities in a dashboard.

## Learning Guide

Start with [docs/learning-path.md](docs/learning-path.md). It explains the project step by step from a data analyst/data engineer perspective.

## Roadmap

- Add SQL-based transformations with DuckDB.
- Add exploratory data analysis notebook.
- Add SHAP model explainability.
- Add OpenAI-powered executive summaries.
- Add Docker for one-command local deployment.
