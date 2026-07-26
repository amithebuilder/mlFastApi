import pytest

from app.ml.dataset import get_dataset_info, load_dataset, validate_dataset
from app.core.errors import DatasetNotFoundError, DatasetEmptyError


def test_load_dataset_from_csv(sample_csv):
    df = load_dataset(sample_csv)
    assert len(df) == 10
    assert "churn" in df.columns


def test_load_dataset_file_not_found():
    with pytest.raises(DatasetNotFoundError):
        load_dataset("/nonexistent/path.csv")


def test_validate_dataset(sample_dataframe):
    df = validate_dataset(sample_dataframe)
    assert len(df) == 10


def test_get_dataset_info(sample_dataframe):
    info = get_dataset_info(sample_dataframe)
    assert info["rows"] == 10
    assert info["columns"] == 10
    assert "churn" in info["feature_names"]
    assert "0" in info["churn_distribution"] or "1" in info["churn_distribution"]
