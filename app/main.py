from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api.routes import dataset, health, model, predict
from app.core.errors import (
    ChurnServiceError,
    churn_service_error_handler,
    http_exception_handler,
    unhandled_exception_handler,
)
from app.core.logging import logger
from app.ml.registry import registry


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting churn service...")
    loaded = registry.load_model()
    if loaded:
        logger.info("Pre-trained model loaded successfully")
    else:
        logger.info("No pre-trained model found — train via POST /model/train")
    yield
    logger.info("Shutting down churn service...")


app = FastAPI(
    title="ML Churn Prediction Service",
    description="FastAPI service for predicting customer churn using scikit-learn models.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_exception_handler(ChurnServiceError, churn_service_error_handler)
app.add_exception_handler(HTTPException, http_exception_handler)
app.add_exception_handler(Exception, unhandled_exception_handler)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "code": "VALIDATION_ERROR",
            "message": "Request validation failed.",
            "details": str(exc.errors()),
        },
    )


app.include_router(health.router)
app.include_router(dataset.router)
app.include_router(model.router)
app.include_router(predict.router)
