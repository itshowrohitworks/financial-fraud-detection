# Validate the credit card transaction dataset:

import pandas as pd


EXPECTED_COLUMNS = {
    "Time",
    "Amount",
    "Class",
    *[f"V{i}" for i in range(1, 29)],
}


def validate_transactions(
    dataframe: pd.DataFrame,
) -> dict:
    missing_columns = EXPECTED_COLUMNS - set(dataframe.columns)
    unexpected_columns = set(dataframe.columns) - EXPECTED_COLUMNS

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if unexpected_columns:
        raise ValueError(
            f"Unexpected columns: {sorted(unexpected_columns)}"
        )

    if dataframe.empty:
        raise ValueError("Dataset contains no observations.")

    missing_values = int(dataframe.isna().sum().sum())
    duplicate_rows = int(dataframe.duplicated().sum())

    invalid_target = not dataframe["Class"].isin([0, 1]).all()

    if invalid_target:
        raise ValueError("Class must contain only 0 and 1.")

    if not pd.api.types.is_numeric_dtype(dataframe["Amount"]):
        raise ValueError("Amount must be numeric.")

    if not pd.api.types.is_numeric_dtype(dataframe["Time"]):
        raise ValueError("Time must be numeric.")

    if (dataframe["Amount"] < 0).any():
        raise ValueError("Negative transaction amounts detected.")

    fraud_count = int((dataframe["Class"] == 1).sum())
    legitimate_count = int((dataframe["Class"] == 0).sum())

    return {
        "rows": int(len(dataframe)),
        "columns": int(len(dataframe.columns)),
        "missing_values": missing_values,
        "duplicate_rows": duplicate_rows,
        "fraud_transactions": fraud_count,
        "legitimate_transactions": legitimate_count,
        "fraud_percentage": round(
            fraud_count / len(dataframe) * 100, 5
        ),
        "validation_status": "passed",
    }