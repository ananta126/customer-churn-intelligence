import pandas as pd


def summarize_segments(scored_customers: pd.DataFrame) -> pd.DataFrame:
    """Create a business-friendly risk summary for dashboarding."""
    return (
        scored_customers.groupby("risk_segment", observed=True)
        .agg(
            customers=("customer_id", "count"),
            avg_churn_probability=("churn_probability", "mean"),
            avg_monthly_spend=("monthly_spend", "mean"),
            avg_tenure_months=("tenure_months", "mean"),
            avg_support_tickets=("support_tickets_90_days", "mean"),
        )
        .round(2)
        .reset_index()
    )


def retention_recommendation(customer: pd.Series) -> str:
    """Translate model-adjacent signals into a retention action."""
    if customer["support_tickets_90_days"] >= 3:
        return "Prioritize customer success outreach and resolve support backlog."
    if customer["logins_last_30_days"] <= 3:
        return "Trigger re-engagement campaign with onboarding tips."
    if customer["contract_type"] == "month_to_month" and customer["tenure_months"] < 8:
        return "Offer annual-plan incentive after first value milestone."
    if customer["nps_score"] < 0:
        return "Ask for feedback and route account to retention specialist."
    return "Monitor account and send personalized product value recap."
