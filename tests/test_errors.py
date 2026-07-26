def test_predict_without_model(clean_client, sample_features):
    resp = clean_client.post("/predict", json=sample_features)
    assert resp.status_code == 400
    data = resp.json()
    assert data["code"] == "MODEL_NOT_TRAINED"


def test_train_unsupported_model(client):
    resp = client.post(
        "/model/train",
        json={"model_type": "xgboost", "hyperparameters": {}},
    )
    assert resp.status_code == 400
    data = resp.json()
    assert data["code"] == "UNSUPPORTED_MODEL_TYPE"


def test_predict_invalid_features(client):
    client.post("/model/train", json={"model_type": "logreg", "hyperparameters": {}})
    resp = client.post("/predict", json=[{"monthly_fee": "not_a_number"}])
    assert resp.status_code == 422
    data = resp.json()
    assert data["code"] == "VALIDATION_ERROR"


def test_predict_empty_list(client):
    client.post("/model/train", json={"model_type": "logreg", "hyperparameters": {}})
    resp = client.post("/predict", json=[])
    assert resp.status_code == 200
    assert resp.json() == []
