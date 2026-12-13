# Split transaction data into training and testing sets:

import pandas as pd
from sklearn.model_selection import train_test_split


def split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.20,
    random_state: int = 42,
):
    if len(X) != len(y):
        raise ValueError("X and y must contain the same number of rows.")

    if y.nunique() != 2:
        raise ValueError("Expected a binary classification target.")

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )