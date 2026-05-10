from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODEL_DIR = PROJECT_ROOT / "models"

RAW_CUSTOMERS_PATH = RAW_DATA_DIR / "customers.csv"
PROCESSED_FEATURES_PATH = PROCESSED_DATA_DIR / "customer_features.csv"
MODEL_PATH = MODEL_DIR / "churn_model.joblib"


def ensure_project_dirs() -> None:
    """Create local folders used by the pipeline."""
    for path in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODEL_DIR]:
        path.mkdir(parents=True, exist_ok=True)
