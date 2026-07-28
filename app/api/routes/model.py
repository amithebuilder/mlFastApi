from fastapi import APIRouter, Query

from app.core.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from app.core.errors import ChurnServiceError, ModelNotTrainedError
from app.core.logging import logger
from app.ml.dataset import load_dataset, validate_dataset
from app.ml.preprocessing import split_features_target, split_train_test
from app.ml.registry import registry
from app.ml.training import build_pipeline, evaluate_pipeline, train_pipeline
from app.schemas.common import ModelSchemaResponse
from app.schemas.model import (
    MetricsResponse,
    ModelStatusResponse,
    TrainingConfigChurn,
    TrainingResultChurn,
)

router = APIRouter(prefix="/model", tags=["model"])


@router.post(
    "/train",
    response_model=TrainingResultChurn,
    summary="Train a churn classification model",
    responses={400: {"description": "Training error"}},
)
def train_model(config: TrainingConfigChurn = TrainingConfigChurn()):
    logger.info(
        "Training requested: model_type=%s, params=%s",
        config.model_type,
        config.hyperparameters,
    )

    df = load_dataset()
    df = validate_dataset(df)
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = split_train_test(X, y)

    try:
        pipeline = build_pipeline(config.model_type, config.hyperparameters)
        train_pipeline(pipeline, X_train, y_train)
        metrics = evaluate_pipeline(pipeline, X_test, y_test)
    except ChurnServiceError:
        raise
    except Exception as e:
        raise ChurnServiceError(
            code="TRAINING_ERROR",
            message=f"Model training failed: {type(e).__name__}",
            details=str(e),
        )

    registry.save_model(pipeline, config.model_type, config.hyperparameters, metrics)

    return TrainingResultChurn(
        model_type=config.model_type,
        hyperparameters=config.hyperparameters,
        accuracy=metrics["accuracy"],
        f1=metrics["f1"],
        roc_auc=metrics["roc_auc"],
        train_size=len(X_train),
        test_size=len(X_test),
    )


@router.get(
    "/status",
    response_model=ModelStatusResponse,
    summary="Current model status and metrics",
)
def model_status():
    return registry.get_status()


@router.get(
    "/metrics",
    response_model=MetricsResponse,
    summary="Training history and metrics",
)
def model_metrics(model_type: str | None = Query(default=None)):
    history = registry.get_history(model_type)
    latest = history[-1] if history else None
    return MetricsResponse(latest=latest, history=history)


@router.get(
    "/schema",
    response_model=ModelSchemaResponse,
    summary="Expected feature schema for prediction requests",
)
def model_schema():
    from app.schemas.churn import DeviceTypeEnum, PaymentMethodEnum, RegionEnum
    from app.schemas.common import FeatureSchemaDetail

    allowed_values_map = {
        "region": [e.value for e in RegionEnum],
        "device_type": [e.value for e in DeviceTypeEnum],
        "payment_method": [e.value for e in PaymentMethodEnum],
        "autopay_enabled": ["0", "1"],
    }

    feature_details = {}
    for f in NUMERIC_FEATURES:
        if f == "autopay_enabled":
            feature_details[f] = FeatureSchemaDetail(
                type="binary (0 or 1)", allowed_values=allowed_values_map[f]
            )
        else:
            feature_details[f] = FeatureSchemaDetail(type="numeric (float/int)")
    for f in CATEGORICAL_FEATURES:
        feature_details[f] = FeatureSchemaDetail(
            type="categorical (string)", allowed_values=allowed_values_map[f]
        )

    return ModelSchemaResponse(
        numeric_features=NUMERIC_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
        feature_details=feature_details,
    )
