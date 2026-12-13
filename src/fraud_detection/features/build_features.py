# Create additional features for fraud detection:

import numpy as np
import pandas as pd


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    features = df.copy()

    # Time is measured in seconds from the dataset's first transaction.
    seconds_per_day = 24 * 60 * 60

    features["Hour"] = (
        (features["Time"] % seconds_per_day) // 3600
    ).astype(int)

    # Log transformation handles the skewness of transaction amounts.
    features["LogAmount"] = np.log1p(features["Amount"])

    return features