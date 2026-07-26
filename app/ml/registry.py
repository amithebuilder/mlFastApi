import json
from datetime import datetime, timezone

import joblib
from sklearn.pipeline import Pipeline

from app.core.config import MODEL_META_PATH, MODEL_PATH, MODELS_DIR, TRAINING_HISTORY_PATH
from app.core.logging import logger


class ModelRegistry:
    def __init__(self):
        self.pipeline: Pipeline | None = None
        self.model_type: str | None = None
        self.hyperparameters: dict | None = None
        self.trained_at: str | None = None
        self.metrics: dict | None = None

    def save_model(
        self,
        pipeline: Pipeline,
        model_type: str,
        hyperparameters: dict,
        metrics: dict,
    ) -> None:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)

        joblib.dump(pipeline, MODEL_PATH)

        now = datetime.now(timezone.utc).isoformat()
        meta = {
            "model_type": model_type,
            "hyperparameters": hyperparameters,
            "trained_at": now,
            "metrics": metrics,
        }
        MODEL_META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        self.pipeline = pipeline
        self.model_type = model_type
        self.hyperparameters = hyperparameters
        self.trained_at = now
        self.metrics = metrics

        self._append_history(meta)
        logger.info("Model saved: %s", MODEL_PATH)

    def load_model(self) -> bool:
        if not MODEL_PATH.exists() or not MODEL_META_PATH.exists():
            logger.info("No saved model found at %s", MODEL_PATH)
            return False

        self.pipeline = joblib.load(MODEL_PATH)
        meta = json.loads(MODEL_META_PATH.read_text(encoding="utf-8"))
        self.model_type = meta["model_type"]
        self.hyperparameters = meta["hyperparameters"]
        self.trained_at = meta["trained_at"]
        self.metrics = meta["metrics"]

        logger.info("Model loaded from disk: type=%s", self.model_type)
        return True

    @property
    def is_trained(self) -> bool:
        return self.pipeline is not None

    def get_status(self) -> dict:
        return {
            "is_trained": self.is_trained,
            "model_type": self.model_type,
            "hyperparameters": self.hyperparameters,
            "trained_at": self.trained_at,
            "accuracy": self.metrics.get("accuracy") if self.metrics else None,
            "f1": self.metrics.get("f1") if self.metrics else None,
            "roc_auc": self.metrics.get("roc_auc") if self.metrics else None,
        }

    def _append_history(self, meta: dict) -> None:
        history = self._load_history()
        history.append({
            "timestamp": meta["trained_at"],
            "model_type": meta["model_type"],
            "hyperparameters": meta["hyperparameters"],
            "accuracy": meta["metrics"]["accuracy"],
            "f1": meta["metrics"]["f1"],
            "roc_auc": meta["metrics"]["roc_auc"],
        })
        TRAINING_HISTORY_PATH.write_text(
            json.dumps(history, indent=2), encoding="utf-8"
        )

    def _load_history(self) -> list[dict]:
        if not TRAINING_HISTORY_PATH.exists():
            return []
        try:
            return json.loads(TRAINING_HISTORY_PATH.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return []

    def get_history(self, model_type: str | None = None) -> list[dict]:
        history = self._load_history()
        if model_type:
            history = [h for h in history if h["model_type"] == model_type]
        return history


registry = ModelRegistry()
