import pandas as pd

from fraud_detection.features.build_features import build_features
from fraud_detection.processing.preprocessing import split_features_target


def test_build_features():
    df = pd.DataFrame({
        "Time": [0, 3600, 7200],
        "Amount": [10.0, 100.0, 0.0],
        "Class": [0, 1, 0],
    })

    result = build_features(df)

    assert "Hour" in result.columns
    assert "LogAmount" in result.columns
    assert result["Hour"].tolist() == [0, 1, 2]
    assert result["LogAmount"].iloc[2] == 0.0


def test_split_features_target():
    df = pd.DataFrame({
        "Amount": [10.0, 20.0],
        "Class": [0, 1],
    })

    X, y = split_features_target(df)

    assert "Class" not in X.columns
    assert y.tolist() == [0, 1]