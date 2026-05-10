import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from churn_intelligence.config import PROCESSED_FEATURES_PATH  # noqa: E402
from churn_intelligence.insights import retention_recommendation, summarize_segments  # noqa: E402
from churn_intelligence.pipeline import run_training_pipeline  # noqa: E402


st.set_page_config(page_title="Customer Churn Intelligence", layout="wide")

st.title("Customer Churn Intelligence")
st.caption("Analytics, machine learning, and retention recommendations in one workflow.")

if st.button("Run training pipeline"):
    with st.spinner("Generating data, training model, and scoring customers..."):
        metrics = run_training_pipeline()
    st.success(f"Pipeline complete. ROC AUC: {metrics['roc_auc']}")

if not PROCESSED_FEATURES_PATH.exists():
    st.info("Run the training pipeline to generate scored customer data.")
    st.stop()

df = pd.read_csv(PROCESSED_FEATURES_PATH)

metric_cols = st.columns(4)
metric_cols[0].metric("Customers", f"{len(df):,}")
metric_cols[1].metric("Churn rate", f"{df['churned'].mean():.1%}")
metric_cols[2].metric("Avg risk", f"{df['churn_probability'].mean():.1%}")
metric_cols[3].metric("High risk", f"{(df['risk_segment'] == 'high').mean():.1%}")

left, right = st.columns([1, 1])

with left:
    st.subheader("Risk Segments")
    segment_summary = summarize_segments(df)
    fig = px.bar(
        segment_summary,
        x="risk_segment",
        y="customers",
        color="risk_segment",
        color_discrete_map={"low": "#2f9e44", "medium": "#f08c00", "high": "#c92a2a"},
    )
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Churn Risk vs Customer Value")
    fig = px.scatter(
        df,
        x="monthly_spend",
        y="churn_probability",
        color="risk_segment",
        hover_data=["customer_id", "plan", "contract_type", "tenure_months"],
        color_discrete_map={"low": "#2f9e44", "medium": "#f08c00", "high": "#c92a2a"},
    )
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Highest-Risk Customers")
top_risk = df.sort_values("churn_probability", ascending=False).head(15).copy()
top_risk["recommended_action"] = top_risk.apply(retention_recommendation, axis=1)
st.dataframe(
    top_risk[
        [
            "customer_id",
            "plan",
            "contract_type",
            "tenure_months",
            "monthly_spend",
            "churn_probability",
            "risk_segment",
            "recommended_action",
        ]
    ],
    use_container_width=True,
)
