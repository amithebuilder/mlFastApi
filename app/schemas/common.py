from pydantic import BaseModel


class ErrorResponse(BaseModel):
    code: str
    message: str
    details: str | None = None


class DatasetInfoResponse(BaseModel):
    rows: int
    columns: int
    feature_names: list[str]
    churn_distribution: dict[str, int]


class SplitInfoResponse(BaseModel):
    train_size: int
    test_size: int
    train_churn_distribution: dict[str, int]
    test_churn_distribution: dict[str, int]


class HealthResponse(BaseModel):
    status: str = "ok"
    model_loaded: bool
    dataset_available: bool


class FeatureSchemaDetail(BaseModel):
    type: str
    allowed_values: list[str] | None = None


class ModelSchemaResponse(BaseModel):
    numeric_features: list[str]
    categorical_features: list[str]
    feature_details: dict[str, FeatureSchemaDetail]
