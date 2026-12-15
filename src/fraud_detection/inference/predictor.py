# Generate fraud probabilities using the trained XGBoost model:

import numpy as np
import pandas as pd

from fraud_detection.features.build_features import build_features
from fraud_detection.inference.model_loader import (
    load_xgboost_model,
    get_model_feature_names,
)


RAW_FEATURES = [
    "Time",
    *[f"V{i}" for i in range(1, 29)],
    "Amount",
]


def prepare_transaction_data(
    data: dict | list[dict] | pd.DataFrame,
) -> pd.DataFrame:
    if isinstance(data, dict):
        dataframe = pd.DataFrame([data])
    elif isinstance(data, list):
        dataframe = pd.DataFrame(data)
    elif isinstance(data, pd.DataFrame):
        dataframe = data.copy()
    else:
        raise TypeError(
            "Input must be a dictionary, list of dictionaries, "
            "or pandas DataFrame."
        )

    if dataframe.empty:
        raise ValueError("Transaction input cannot be empty.")

    if "Class" in dataframe.columns:
        raise ValueError(
            "Class is the target column and must not be supplied."
        )

    missing_columns = set(RAW_FEATURES) - set(dataframe.columns)
    unexpected_columns = set(dataframe.columns) - set(RAW_FEATURES)

    if missing_columns:
        raise ValueError(
            f"Missing transaction features: {sorted(missing_columns)}"
        )

    if unexpected_columns:
        raise ValueError(
            f"Unexpected transaction features: {sorted(unexpected_columns)}"
        )

    dataframe = dataframe[RAW_FEATURES].copy()

    for column in RAW_FEATURES:
        dataframe[column] = pd.to_numeric(
            dataframe[column],
            errors="raise",
        )

    if not np.isfinite(dataframe.to_numpy(dtype=float)).all():
        raise ValueError("Transaction features must be finite numbers.")

    if (dataframe["Time"] < 0).any():
        raise ValueError("Time cannot be negative.")

    if (dataframe["Amount"] < 0).any():
        raise ValueError("Amount cannot be negative.")

    return dataframe


def predict_fraud_probability(
    data: dict | list[dict] | pd.DataFrame,
    model=None,
) -> np.ndarray:
    if model is None:
        model = load_xgboost_model()

    raw_data = prepare_transaction_data(data)

    engineered_data = build_features(raw_data)

    expected_features = get_model_feature_names(model)

    missing_features = set(expected_features) - set(engineered_data.columns)

    if missing_features:
        raise ValueError(
            f"Missing model features: {sorted(missing_features)}"
        )

    model_input = engineered_data[expected_features]

    probabilities = model.predict_proba(model_input)[:, 1]

    return probabilities