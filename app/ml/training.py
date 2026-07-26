import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.core.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from app.core.errors import UnsupportedModelTypeError
from app.core.logging import logger


SUPPORTED_MODELS = {
    "logreg": LogisticRegression,
    "random_forest": RandomForestClassifier,
}


def _build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def build_pipeline(model_type: str, hyperparameters: dict) -> Pipeline:
    if model_type not in SUPPORTED_MODELS:
        raise UnsupportedModelTypeError(model_type)

    model_cls = SUPPORTED_MODELS[model_type]
    model = model_cls(**hyperparameters)

    pipeline = Pipeline([
        ("preprocessor", _build_preprocessor()),
        ("classifier", model),
    ])

    logger.info("Pipeline built: model_type=%s, params=%s", model_type, hyperparameters)
    return pipeline


def train_pipeline(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Pipeline:
    pipeline.fit(X_train, y_train)
    logger.info("Pipeline training complete")
    return pipeline


def evaluate_pipeline(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float]:
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "f1": round(f1_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
    }

    logger.info("Evaluation metrics: %s", metrics)
    return metrics
