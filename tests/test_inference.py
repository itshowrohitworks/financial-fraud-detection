# Tests for the fraud detection inference pipeline:

import pandas as pd
import pytest

from fraud_detection.inference.predictor import (
    predict_fraud_probability,
    prepare_transaction_data,
)
from fraud_detection.inference.model_loader import load_xgboost_model


@pytest.fixture(scope="module")
def model():
    return load_xgboost_model()


@pytest.fixture
def valid_transaction():
    return {
        "Time": 10000.0,
        **{f"V{i}": 0.1 for i in range(1, 29)},
        "Amount": 125.50,
    }


def test_valid_transaction_preparation(valid_transaction):
    result = prepare_transaction_data(valid_transaction)

    assert result.shape == (1, 30)
    assert "Class" not in result.columns


def test_missing_feature_rejected():
    with pytest.raises(ValueError, match="Missing transaction features"):
        prepare_transaction_data({"Time": 100.0})


def test_negative_amount_rejected(valid_transaction):
    valid_transaction["Amount"] = -10.0

    with pytest.raises(ValueError, match="Amount cannot be negative"):
        prepare_transaction_data(valid_transaction)


def test_class_column_rejected(valid_transaction):
    valid_transaction["Class"] = 0

    with pytest.raises(ValueError, match="target column"):
        prepare_transaction_data(valid_transaction)


def test_prediction_probability_range(model, valid_transaction):
    probability = predict_fraud_probability(
        valid_transaction,
        model=model,
    )

    assert len(probability) == 1
    assert 0.0 <= probability[0] <= 1.0


def test_batch_prediction(model, valid_transaction):
    transactions = [
        valid_transaction,
        {**valid_transaction, "Amount": 250.0},
    ]

    probabilities = predict_fraud_probability(
        transactions,
        model=model,
    )

    assert len(probabilities) == 2
    assert all(0.0 <= value <= 1.0 for value in probabilities)


def test_dataframe_input(model, valid_transaction):
    dataframe = pd.DataFrame([valid_transaction])

    probabilities = predict_fraud_probability(
        dataframe,
        model=model,
    )

    assert probabilities.shape == (1,)