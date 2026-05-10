import numpy as np
import pandas as pd


def generate_synthetic_customers(n_customers: int = 2_500, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic training dataset when no company data is available.

    The target variable, `churned`, is intentionally linked to business drivers:
    short tenure, low engagement, many support tickets, expensive plans, and
    month-to-month contracts all increase churn risk.
    """
    rng = np.random.default_rng(seed)

    contract_type = rng.choice(
        ["month_to_month", "one_year", "two_year"],
        size=n_customers,
        p=[0.58, 0.28, 0.14],
    )
    plan = rng.choice(["basic", "pro", "enterprise"], size=n_customers, p=[0.48, 0.38, 0.14])
    region = rng.choice(["north", "south", "east", "west"], size=n_customers)

    tenure_months = rng.integers(1, 73, size=n_customers)
    monthly_spend = np.round(
        rng.normal(55, 18, size=n_customers)
        + np.where(plan == "pro", 28, 0)
        + np.where(plan == "enterprise", 72, 0),
        2,
    )
    monthly_spend = np.clip(monthly_spend, 12, None)

    logins_last_30_days = rng.poisson(9, size=n_customers) + np.where(plan == "enterprise", 4, 0)
    support_tickets_90_days = rng.poisson(1.2, size=n_customers)
    late_payments_12_months = rng.poisson(0.5, size=n_customers)
    feature_usage_score = np.clip(rng.normal(62, 20, size=n_customers), 0, 100)
    nps_score = np.clip(rng.normal(36, 28, size=n_customers), -100, 100)

    churn_pressure = (
        -2.1
        + 1.0 * (contract_type == "month_to_month")
        - 0.9 * (contract_type == "two_year")
        + 0.9 * (tenure_months < 8)
        + 0.55 * (support_tickets_90_days >= 3)
        + 0.5 * (late_payments_12_months >= 2)
        - 0.04 * logins_last_30_days
        - 0.015 * feature_usage_score
        - 0.008 * nps_score
        + 0.007 * monthly_spend
    )
    churn_probability = 1 / (1 + np.exp(-churn_pressure))
    churned = rng.binomial(1, churn_probability)

    return pd.DataFrame(
        {
            "customer_id": [f"CUST-{i:05d}" for i in range(1, n_customers + 1)],
            "region": region,
            "plan": plan,
            "contract_type": contract_type,
            "tenure_months": tenure_months,
            "monthly_spend": monthly_spend,
            "logins_last_30_days": logins_last_30_days,
            "support_tickets_90_days": support_tickets_90_days,
            "late_payments_12_months": late_payments_12_months,
            "feature_usage_score": np.round(feature_usage_score, 1),
            "nps_score": np.round(nps_score, 1),
            "churned": churned,
        }
    )
