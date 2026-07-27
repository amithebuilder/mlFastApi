def test_root(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.json()["message"] == "ml churn service is running"


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert "model_loaded" in data
    assert "dataset_available" in data


def test_dataset_preview(client):
    resp = client.get("/dataset/preview?n=3")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 3


def test_dataset_info(client):
    resp = client.get("/dataset/info")
    assert resp.status_code == 200
    data = resp.json()
    assert data["rows"] == 2000
    assert "churn_distribution" in data


def test_dataset_split_info(client):
    resp = client.get("/dataset/split-info")
    assert resp.status_code == 200
    data = resp.json()
    assert "train_size" in data
    assert "test_size" in data
    assert data["train_size"] + data["test_size"] == 2000


def test_model_train_logreg(client):
    resp = client.post(
        "/model/train",
        json={"model_type": "logreg", "hyperparameters": {"max_iter": 200}},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["model_type"] == "logreg"
    assert 0 <= data["accuracy"] <= 1
    assert 0 <= data["f1"] <= 1
    assert 0 <= data["roc_auc"] <= 1


def test_model_train_random_forest(client):
    resp = client.post(
        "/model/train",
        json={"model_type": "random_forest", "hyperparameters": {"n_estimators": 10}},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["model_type"] == "random_forest"


def test_model_status_after_train(client):
    client.post("/model/train", json={"model_type": "logreg", "hyperparameters": {}})
    resp = client.get("/model/status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["is_trained"] is True
    assert data["model_type"] == "logreg"


def test_model_status_before_train(clean_client):
    resp = clean_client.get("/model/status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["is_trained"] is False


def test_model_schema(client):
    resp = client.get("/model/schema")
    assert resp.status_code == 200
    data = resp.json()
    assert "numeric_features" in data
    assert "categorical_features" in data


def test_model_metrics(client):
    client.post("/model/train", json={"model_type": "logreg", "hyperparameters": {}})
    resp = client.get("/model/metrics")
    assert resp.status_code == 200
    data = resp.json()
    assert data["latest"] is not None
    assert len(data["history"]) >= 1


def test_predict_success(client, sample_features):
    client.post("/model/train", json={"model_type": "logreg", "hyperparameters": {}})
    resp = client.post("/predict", json=sample_features)
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 1
    assert "churn" in data[0]
    assert "churn_probability" in data[0]
    assert "stay_probability" in data[0]


def test_predict_single_object(client, sample_features):
    client.post("/model/train", json={"model_type": "logreg", "hyperparameters": {}})
    resp = client.post("/predict", json=sample_features[0])
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 1
    assert "churn" in data[0]
    assert "churn_probability" in data[0]


def test_predict_multiple(client, sample_features):
    client.post("/model/train", json={"model_type": "logreg", "hyperparameters": {}})
    features = sample_features * 3
    resp = client.post("/predict", json=features)
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 3
