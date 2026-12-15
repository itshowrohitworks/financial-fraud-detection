# Integration tests for the fraud detection API:

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app


client = TestClient(app)


@pytest.fixture
def valid_transaction():
    return {
        "Time": 10000.0,
        **{f"V{i}": 0.1 for i in range(1, 29)},
        "Amount": 125.50,
    }


def test_health_endpoint():
    response = client.get("/api/v1/health/")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_single_prediction(valid_transaction):
    response = client.post(
        "/api/v1/predict/",
        json=valid_transaction,
    )

    assert response.status_code == 200

    result = response.json()

    assert 0.0 <= result["fraud_probability"] <= 1.0
    assert result["risk_level"] in [
        "Low",
        "Medium",
        "High",
        "Critical",
    ]
    assert "recommended_action" in result


def test_batch_prediction(valid_transaction):
    transactions = [
        valid_transaction,
        {**valid_transaction, "Amount": 250.0},
    ]

    response = client.post(
        "/api/v1/predict/batch",
        json={"transactions": transactions},
    )

    assert response.status_code == 200

    result = response.json()

    assert result["total_transactions"] == 2
    assert len(result["predictions"]) == 2


def test_missing_feature_rejected(valid_transaction):
    valid_transaction.pop("Amount")

    response = client.post(
        "/api/v1/predict/",
        json=valid_transaction,
    )

    assert response.status_code == 422


def test_negative_amount_rejected(valid_transaction):
    valid_transaction["Amount"] = -100.0

    response = client.post(
        "/api/v1/predict/",
        json=valid_transaction,
    )

    assert response.status_code == 422


def test_unexpected_feature_rejected(valid_transaction):
    valid_transaction["Class"] = 0

    response = client.post(
        "/api/v1/predict/",
        json=valid_transaction,
    )

    assert response.status_code == 422


def test_empty_batch_rejected():
    response = client.post(
        "/api/v1/predict/batch",
        json={"transactions": []},
    )

    assert response.status_code == 422