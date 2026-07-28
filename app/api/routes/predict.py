from fastapi import APIRouter, Request
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError

from app.core.errors import ModelNotTrainedError
from app.core.logging import logger
from app.ml.preprocessing import features_to_dataframe
from app.ml.registry import registry
from app.schemas.churn import FeatureVectorChurn, PredictionResponseChurn

router = APIRouter(tags=["predict"])


@router.post(
    "/predict",
    response_model=list[PredictionResponseChurn],
    summary="Predict churn for one or more clients",
    responses={
        200: {
            "description": "Successful prediction",
            "content": {
                "application/json": {
                    "examples": {
                        "single": {
                            "summary": "Single client",
                            "value": [
                                {
                                    "churn": 1,
                                    "churn_probability": 0.73,
                                    "stay_probability": 0.27,
                                }
                            ],
                        },
                    }
                }
            },
        },
        400: {"description": "Model not trained or invalid features"},
    },
)
async def predict(request: Request):
    if not registry.is_trained:
        raise ModelNotTrainedError()

    body = await request.json()

    try:
        if isinstance(body, dict):
            features = [FeatureVectorChurn(**body)]
        elif isinstance(body, list):
            features = [FeatureVectorChurn(**item) for item in body]
        else:
            raise RequestValidationError(
                [{"msg": "Expected a JSON object or array", "type": "value_error"}]
            )
    except (ValidationError, TypeError) as e:
        errors = e.errors() if isinstance(e, ValidationError) else [{"msg": str(e), "type": "type_error"}]
        raise RequestValidationError(errors)

    if not features:
        return []

    df = features_to_dataframe(features)
    predictions = registry.pipeline.predict(df)
    probabilities = registry.pipeline.predict_proba(df)

    results = []
    for pred, proba in zip(predictions, probabilities):
        results.append(
            PredictionResponseChurn(
                churn=int(pred),
                churn_probability=round(float(proba[1]), 4),
                stay_probability=round(float(proba[0]), 4),
            )
        )

    logger.info("Prediction served for %d client(s)", len(features))
    return results
