import pandas as pd
from pydantic import ValidationError

from app.core.config import ALL_FEATURES, DATASET_PATH, TARGET
from app.core.errors import DatasetEmptyError, DatasetNotFoundError, InvalidFeaturesError
from app.core.logging import logger
from app.schemas.churn import DatasetRowChurn


def load_dataset(path: str | None = None) -> pd.DataFrame:
    dataset_path = path or str(DATASET_PATH)
    try:
        df = pd.read_csv(dataset_path)
    except FileNotFoundError:
        raise DatasetNotFoundError(dataset_path)

    if df.empty:
        raise DatasetEmptyError()

    logger.info("Dataset loaded: %d rows, %d columns", len(df), len(df.columns))
    return df


def validate_dataset(df: pd.DataFrame) -> pd.DataFrame:
    required_columns = ALL_FEATURES + [TARGET]
    missing = set(required_columns) - set(df.columns)
    if missing:
        raise DatasetEmptyError()

    df = df[required_columns].copy()
    df = df.dropna()

    if df.empty:
        raise DatasetEmptyError()

    invalid_rows = []
    for idx, row in df.iterrows():
        try:
            DatasetRowChurn(**row.to_dict())
        except ValidationError:
            invalid_rows.append(idx)

    if invalid_rows:
        df = df.drop(index=invalid_rows)
        logger.warning("Dropped %d invalid rows from dataset", len(invalid_rows))

    if df.empty:
        raise InvalidFeaturesError("All rows failed validation against DatasetRowChurn schema")

    return df.reset_index(drop=True)


def get_dataset_info(df: pd.DataFrame) -> dict:
    churn_counts = df[TARGET].value_counts().to_dict()
    return {
        "rows": len(df),
        "columns": len(df.columns),
        "feature_names": list(df.columns),
        "churn_distribution": {str(k): int(v) for k, v in churn_counts.items()},
    }
