from fastapi import APIRouter

from app.core.config import DATASET_PATH
from app.ml.registry import registry
from app.schemas.common import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/", summary="Root endpoint")
def root():
    return {"message": "ml churn service is running"}


@router.get("/health", response_model=HealthResponse, summary="Service health check")
def health():
    return HealthResponse(
        status="ok",
        model_loaded=registry.is_trained,
        dataset_available=DATASET_PATH.exists(),
    )
