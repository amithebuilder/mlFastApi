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


def test_predict_invalid_region(client):
    client.post("/model/train", json={"model_type": "logreg", "hyperparameters": {}})
    resp = client.post("/predict", json={
        "monthly_fee": 29.99,
        "usage_hours": 15.5,
        "support_requests": 2,
        "account_age_months": 12,
        "failed_payments": 0,
        "region": "mars",
        "device_type": "mobile",
        "payment_method": "card",
        "autopay_enabled": 1,
    })
    assert resp.status_code == 422
    data = resp.json()
    assert data["code"] == "VALIDATION_ERROR"


def test_predict_invalid_autopay(client):
    client.post("/model/train", json={"model_type": "logreg", "hyperparameters": {}})
    resp = client.post("/predict", json={
        "monthly_fee": 29.99,
        "usage_hours": 15.5,
        "support_requests": 2,
        "account_age_months": 12,
        "failed_payments": 0,
        "region": "europe",
        "device_type": "mobile",
        "payment_method": "card",
        "autopay_enabled": 5,
    })
    assert resp.status_code == 422
    data = resp.json()
    assert data["code"] == "VALIDATION_ERROR"


def test_predict_non_object_in_list(client):
    client.post("/model/train", json={"model_type": "logreg", "hyperparameters": {}})
    resp = client.post("/predict", json=[1, 2, 3])
    assert resp.status_code == 422
    data = resp.json()
    assert data["code"] == "VALIDATION_ERROR"


def test_train_invalid_hyperparams(client):
    resp = client.post(
        "/model/train",
        json={"model_type": "logreg", "hyperparameters": {"INVALID_PARAM": 999}},
    )
    assert resp.status_code == 400
    data = resp.json()
    assert data["code"] == "TRAINING_ERROR"
