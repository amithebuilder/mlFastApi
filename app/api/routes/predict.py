from fastapi import APIRouter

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
                    "example": [
                        {
                            "churn": 1,
                            "churn_probability": 0.73,
                            "stay_probability": 0.27,
                        }
                    ]
                }
            },
        },
        400: {"description": "Model not trained or invalid features"},
    },
)
def predict(features: list[FeatureVectorChurn]):
    if not registry.is_trained:
        raise ModelNotTrainedError()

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
