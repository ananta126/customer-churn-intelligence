from churn_intelligence.config import (
    MODEL_PATH,
    PROCESSED_FEATURES_PATH,
    RAW_CUSTOMERS_PATH,
    ensure_project_dirs,
)
from churn_intelligence.data import generate_synthetic_customers
from churn_intelligence.features import build_features
from churn_intelligence.model import save_model, score_customers, train_churn_model


def run_training_pipeline(n_customers: int = 2_500) -> dict[str, float]:
    """Run the full local pipeline from data generation to trained model."""
    ensure_project_dirs()

    customers = generate_synthetic_customers(n_customers=n_customers)
    customers.to_csv(RAW_CUSTOMERS_PATH, index=False)

    features = build_features(customers)
    training_result = train_churn_model(features)
    save_model(training_result.model, MODEL_PATH)

    scored = score_customers(training_result.model, features)
    scored.to_csv(PROCESSED_FEATURES_PATH, index=False)

    return training_result.metrics
