from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
DATASET_PATH = DATA_DIR / "churn_dataset.csv"
TRAINING_HISTORY_PATH = MODELS_DIR / "training_history.json"
MODEL_PATH = MODELS_DIR / "churn_model.joblib"
MODEL_META_PATH = MODELS_DIR / "churn_model_meta.json"

TEST_SIZE = 0.2
RANDOM_STATE = 42

NUMERIC_FEATURES = [
    "monthly_fee",
    "usage_hours",
    "support_requests",
    "account_age_months",
    "failed_payments",
    "autopay_enabled",
]

CATEGORICAL_FEATURES = [
    "region",
    "device_type",
    "payment_method",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "churn"
