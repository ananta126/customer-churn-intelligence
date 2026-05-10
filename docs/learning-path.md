# Learning Path

Use this repo as a guided path from data analyst or data engineer skills toward data science and AI.

## 1. Data Generation

File: `src/churn_intelligence/data.py`

You start with synthetic customer data because public business datasets are often messy, limited, or legally awkward. Synthetic data lets you learn the project structure first.

Key ideas:

- rows represent customers
- columns are business signals
- `churned` is the target variable
- the target is influenced by realistic churn drivers

## 2. Feature Engineering

File: `src/churn_intelligence/features.py`

Raw columns are useful, but models often improve when you create better signals.

Examples in this repo:

- `spend_per_login`: high spend with low engagement can be risky
- `support_ticket_rate`: frequent support need relative to tenure can show friction

## 3. Model Training

File: `src/churn_intelligence/model.py`

The model learns patterns from historical customers and predicts churn probability.

Important metrics:

- accuracy: overall correctness
- precision: when the model says high risk, how often is it right?
- recall: how many actual churners did the model catch?
- ROC AUC: how well the model ranks risky customers above safer customers

## 4. Scoring and Segmentation

The model outputs a probability, then the project converts it into low, medium, or high risk. This is important because business teams usually need decisions, not raw model scores.

## 5. Dashboard

File: `dashboard/app.py`

The dashboard turns model output into something a stakeholder can use:

- risk segment counts
- churn risk vs monthly spend
- highest-risk customers
- recommended retention action

## 6. API

File: `src/churn_intelligence/api.py`

The API demonstrates how a model could be used by another application.

Example use case:

- a CRM sends customer data
- the API returns churn probability
- the CRM shows a retention recommendation

## 7. Tests and CI

Files:

- `tests/test_pipeline.py`
- `.github/workflows/ci.yml`

Tests prove the project still works when you change it. CI proves the tests run automatically on GitHub.

## Suggested Next Improvements

- Add SQL transformations with DuckDB.
- Add a notebook for exploratory data analysis.
- Add model explainability with SHAP.
- Add experiment tracking with MLflow.
- Add an OpenAI-generated executive summary after scoring customers.
