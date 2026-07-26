import pandas as pd
from sklearn.model_selection import train_test_split

from app.core.config import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    TARGET,
    TEST_SIZE,
)
from app.core.logging import logger
from app.schemas.churn import FeatureVectorChurn


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = df[ALL_FEATURES]
    y = df[TARGET]
    return X, y


def split_train_test(
    X: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    logger.info(
        "Data split: train=%d, test=%d", len(X_train), len(X_test)
    )
    return X_train, X_test, y_train, y_test


def get_split_info(
    y_train: pd.Series, y_test: pd.Series
) -> dict:
    return {
        "train_size": len(y_train),
        "test_size": len(y_test),
        "train_churn_distribution": {
            str(k): int(v) for k, v in y_train.value_counts().to_dict().items()
        },
        "test_churn_distribution": {
            str(k): int(v) for k, v in y_test.value_counts().to_dict().items()
        },
    }


def features_to_dataframe(features: list[FeatureVectorChurn]) -> pd.DataFrame:
    records = [f.model_dump() for f in features]
    df = pd.DataFrame(records)
    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype(str)
    return df[ALL_FEATURES]
