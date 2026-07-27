from fastapi import Request
from fastapi.responses import JSONResponse


class ChurnServiceError(Exception):
    def __init__(self, code: str, message: str, details: str | None = None):
        self.code = code
        self.message = message
        self.details = details


class ModelNotTrainedError(ChurnServiceError):
    def __init__(self):
        super().__init__(
            code="MODEL_NOT_TRAINED",
            message="Model has not been trained yet. Call POST /model/train first.",
        )


class DatasetNotFoundError(ChurnServiceError):
    def __init__(self, path: str):
        super().__init__(
            code="DATASET_NOT_FOUND",
            message="Dataset file not found.",
            details=f"Expected path: {path}",
        )


class DatasetEmptyError(ChurnServiceError):
    def __init__(self):
        super().__init__(
            code="DATASET_EMPTY",
            message="Dataset is empty or contains no valid rows.",
        )


class InvalidFeaturesError(ChurnServiceError):
    def __init__(self, details: str):
        super().__init__(
            code="INVALID_FEATURES",
            message="Feature validation failed.",
            details=details,
        )


class UnsupportedModelTypeError(ChurnServiceError):
    def __init__(self, model_type: str):
        super().__init__(
            code="UNSUPPORTED_MODEL_TYPE",
            message=f"Model type '{model_type}' is not supported.",
            details="Supported types: logreg, random_forest",
        )


async def churn_service_error_handler(
    request: Request, exc: ChurnServiceError
) -> JSONResponse:
    return JSONResponse(
        status_code=400,
        content={
            "code": exc.code,
            "message": exc.message,
            "details": exc.details,
        },
    )


async def http_exception_handler(request: Request, exc) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "code": "HTTP_ERROR",
            "message": exc.detail if isinstance(exc.detail, str) else str(exc.detail),
            "details": None,
        },
    )


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    from app.core.logging import logger
    logger.error("Unhandled error: %s: %s", type(exc).__name__, exc)
    return JSONResponse(
        status_code=500,
        content={
            "code": "INTERNAL_ERROR",
            "message": f"{type(exc).__name__}: {exc}",
            "details": None,
        },
    )
