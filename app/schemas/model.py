from pydantic import BaseModel, Field


class TrainingConfigChurn(BaseModel):
    model_type: str = Field(
        default="logreg",
        description="Model type: 'logreg' or 'random_forest'",
        examples=["logreg"],
    )
    hyperparameters: dict = Field(
        default_factory=dict,
        description="Model hyperparameters passed to the estimator constructor",
        examples=[{"C": 1.0, "max_iter": 200}],
    )


class TrainingResultChurn(BaseModel):
    model_type: str
    hyperparameters: dict
    accuracy: float
    f1: float
    roc_auc: float
    train_size: int
    test_size: int
    message: str = "Model trained successfully"


class ModelStatusResponse(BaseModel):
    is_trained: bool
    model_type: str | None = None
    hyperparameters: dict | None = None
    trained_at: str | None = None
    accuracy: float | None = None
    f1: float | None = None
    roc_auc: float | None = None


class TrainingHistoryEntry(BaseModel):
    timestamp: str
    model_type: str
    hyperparameters: dict
    accuracy: float
    f1: float
    roc_auc: float


class MetricsResponse(BaseModel):
    latest: TrainingHistoryEntry | None = None
    history: list[TrainingHistoryEntry] = []
