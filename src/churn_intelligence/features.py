import pandas as pd


TARGET = "churned"
CATEGORICAL_FEATURES = ["region", "plan", "contract_type"]
NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_spend",
    "logins_last_30_days",
    "support_tickets_90_days",
    "late_payments_12_months",
    "feature_usage_score",
    "nps_score",
    "spend_per_login",
    "support_ticket_rate",
]


def build_features(customers: pd.DataFrame) -> pd.DataFrame:
    """Create model-ready features from customer records."""
    features = customers.copy()
    features["spend_per_login"] = features["monthly_spend"] / (
        features["logins_last_30_days"].clip(lower=1)
    )
    features["support_ticket_rate"] = features["support_tickets_90_days"] / (
        features["tenure_months"].clip(lower=1)
    )
    return features


def feature_columns() -> list[str]:
    return NUMERIC_FEATURES + CATEGORICAL_FEATURES
