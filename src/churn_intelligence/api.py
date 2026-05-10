from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from churn_intelligence.config import MODEL_PATH
from churn_intelligence.features import build_features
from churn_intelligence.insights import retention_recommendation
from churn_intelligence.model import load_model, score_customers


class CustomerPayload(BaseModel):
    customer_id: str = "CUST-DEMO"
    region: Literal["north", "south", "east", "west"] = "north"
    plan: Literal["basic", "pro", "enterprise"] = "pro"
    contract_type: Literal["month_to_month", "one_year", "two_year"] = "month_to_month"
    tenure_months: int = Field(ge=1, le=120)
    monthly_spend: float = Field(gt=0)
    logins_last_30_days: int = Field(ge=0)
    support_tickets_90_days: int = Field(ge=0)
    late_payments_12_months: int = Field(ge=0)
    feature_usage_score: float = Field(ge=0, le=100)
    nps_score: float = Field(ge=-100, le=100)
    churned: int = 0


app = FastAPI(
    title="Customer Churn Intelligence API",
    description="Scores customer churn risk from account, engagement, and support signals.",
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(payload: CustomerPayload) -> dict[str, object]:
    if not Path(MODEL_PATH).exists():
        raise HTTPException(
            status_code=404,
            detail="Model not found. Run `python scripts/run_pipeline.py` first.",
        )

    model = load_model(MODEL_PATH)
    customer = pd.DataFrame([payload.model_dump()])
    features = build_features(customer)
    scored = score_customers(model, features).iloc[0]

    return {
        "customer_id": scored["customer_id"],
        "churn_probability": round(float(scored["churn_probability"]), 3),
        "risk_segment": str(scored["risk_segment"]),
        "recommended_action": retention_recommendation(scored),
    }
