from fastapi import APIRouter, Query

from app.core.logging import logger
from app.ml.dataset import get_dataset_info, load_dataset, validate_dataset
from app.ml.preprocessing import split_features_target, split_train_test, get_split_info
from app.schemas.common import DatasetInfoResponse, SplitInfoResponse

router = APIRouter(prefix="/dataset", tags=["dataset"])


@router.get("/preview", summary="Preview first N rows of the churn dataset")
def dataset_preview(n: int = Query(default=5, ge=1, le=100)):
    df = load_dataset()
    df = validate_dataset(df)
    rows = df.head(n).to_dict(orient="records")
    logger.info("Dataset preview requested: %d rows", n)
    return rows


@router.get(
    "/info",
    response_model=DatasetInfoResponse,
    summary="Dataset info: shape, features, churn distribution",
)
def dataset_info():
    df = load_dataset()
    df = validate_dataset(df)
    info = get_dataset_info(df)
    logger.info("Dataset info requested")
    return info


@router.get(
    "/split-info",
    response_model=SplitInfoResponse,
    summary="Train/test split sizes and churn distribution",
)
def dataset_split_info():
    df = load_dataset()
    df = validate_dataset(df)
    X, y = split_features_target(df)
    _, _, y_train, y_test = split_train_test(X, y)
    info = get_split_info(y_train, y_test)
    logger.info("Split info requested")
    return info
