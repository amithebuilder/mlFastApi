import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.ml.registry import registry


def _reset_registry():
    registry.pipeline = None
    registry.model_type = None
    registry.hyperparameters = None
    registry.trained_at = None
    registry.metrics = None


@pytest.fixture()
def client():
    from app.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture()
def clean_client():
    """Client with registry forcefully cleared after lifespan loads model."""
    from app.main import app

    with TestClient(app) as c:
        _reset_registry()
        yield c


@pytest.fixture()
def sample_dataframe():
    data = {
        "monthly_fee": [9.99, 19.99, 29.99, 49.99, 9.99, 19.99, 29.99, 49.99, 9.99, 19.99],
        "usage_hours": [10.0, 20.0, 30.0, 5.0, 15.0, 25.0, 35.0, 8.0, 12.0, 22.0],
        "support_requests": [0, 1, 2, 3, 0, 1, 0, 2, 1, 0],
        "account_age_months": [1, 12, 24, 6, 3, 18, 36, 9, 2, 15],
        "failed_payments": [0, 0, 1, 2, 0, 0, 1, 0, 1, 0],
        "region": [
            "europe", "asia", "america", "africa", "europe",
            "asia", "america", "africa", "europe", "asia",
        ],
        "device_type": [
            "mobile", "desktop", "tablet", "mobile", "desktop",
            "tablet", "mobile", "desktop", "tablet", "mobile",
        ],
        "payment_method": [
            "card", "paypal", "crypto", "card", "paypal",
            "crypto", "card", "paypal", "crypto", "card",
        ],
        "autopay_enabled": [1, 0, 1, 0, 1, 0, 1, 0, 1, 0],
        "churn": [0, 0, 1, 1, 0, 0, 1, 1, 0, 0],
    }
    return pd.DataFrame(data)


@pytest.fixture()
def sample_csv(sample_dataframe, tmp_path):
    path = tmp_path / "test_churn.csv"
    sample_dataframe.to_csv(path, index=False)
    return str(path)


@pytest.fixture()
def sample_features():
    return [
        {
            "monthly_fee": 29.99,
            "usage_hours": 15.5,
            "support_requests": 2,
            "account_age_months": 12,
            "failed_payments": 0,
            "region": "europe",
            "device_type": "mobile",
            "payment_method": "card",
            "autopay_enabled": 1,
        }
    ]
