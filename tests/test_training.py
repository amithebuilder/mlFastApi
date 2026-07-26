import pytest

from app.ml.preprocessing import split_features_target, split_train_test
from app.ml.training import build_pipeline, evaluate_pipeline, train_pipeline
from app.core.errors import UnsupportedModelTypeError


def test_split_features_target(sample_dataframe):
    X, y = split_features_target(sample_dataframe)
    assert "churn" not in X.columns
    assert len(y) == 10


def test_build_pipeline_logreg():
    pipeline = build_pipeline("logreg", {"max_iter": 200})
    assert pipeline is not None


def test_build_pipeline_random_forest():
    pipeline = build_pipeline("random_forest", {"n_estimators": 10})
    assert pipeline is not None


def test_build_pipeline_unsupported():
    with pytest.raises(UnsupportedModelTypeError):
        build_pipeline("xgboost", {})


def test_train_and_evaluate(sample_dataframe):
    X, y = split_features_target(sample_dataframe)
    X_train, X_test, y_train, y_test = split_train_test(X, y)

    pipeline = build_pipeline("logreg", {"max_iter": 200})
    train_pipeline(pipeline, X_train, y_train)

    metrics = evaluate_pipeline(pipeline, X_test, y_test)
    assert "accuracy" in metrics
    assert "f1" in metrics
    assert "roc_auc" in metrics
    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["f1"] <= 1
    assert 0 <= metrics["roc_auc"] <= 1
