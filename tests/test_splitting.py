import pandas as pd

from fraud_detection.processing.splitting import split_dataset


def test_split_dataset_preserves_dimensions():
    X = pd.DataFrame({
        "Amount": range(100),
        "Time": range(100, 200),
    })
    y = pd.Series([0] * 90 + [1] * 10)

    X_train, X_test, y_train, y_test = split_dataset(X, y)

    assert len(X_train) == 80
    assert len(X_test) == 20

    assert len(y_train) == 80
    assert len(y_test) == 20


def test_split_dataset_preserves_class_proportions():
    X = pd.DataFrame({"Amount": range(100)})
    y = pd.Series([0] * 90 + [1] * 10)

    _, _, y_train, y_test = split_dataset(X, y)

    assert y_train.mean() == 0.10
    assert y_test.mean() == 0.10