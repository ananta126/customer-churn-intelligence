from churn_intelligence.data import generate_synthetic_customers
from churn_intelligence.features import build_features
from churn_intelligence.model import score_customers, train_churn_model


def test_synthetic_data_has_expected_columns():
    customers = generate_synthetic_customers(n_customers=100, seed=7)

    assert len(customers) == 100
    assert {"customer_id", "monthly_spend", "contract_type", "churned"}.issubset(customers.columns)
    assert customers["churned"].isin([0, 1]).all()


def test_model_training_and_scoring_end_to_end():
    customers = generate_synthetic_customers(n_customers=1_500, seed=11)
    features = build_features(customers)

    result = train_churn_model(features, seed=11)
    scored = score_customers(result.model, features.head(10))

    assert result.metrics["roc_auc"] >= 0.6
    assert scored["churn_probability"].between(0, 1).all()
    assert scored["risk_segment"].notna().all()
