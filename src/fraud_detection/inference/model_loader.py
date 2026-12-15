# Load and validate trained fraud detection models:

from pathlib import Path

import joblib
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[3]

XGBOOST_MODEL_PATH = (
    PROJECT_ROOT / "outputs" / "models" / "xgboost.joblib"
)


def load_xgboost_model() -> XGBClassifier:
    if not XGBOOST_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"XGBoost model not found: {XGBOOST_MODEL_PATH}"
        )

    model = joblib.load(XGBOOST_MODEL_PATH)

    if not isinstance(model, XGBClassifier):
        raise TypeError(
            "Loaded artifact is not an XGBClassifier."
        )

    if not hasattr(model, "predict_proba"):
        raise AttributeError(
            "Loaded model does not support probability predictions."
        )

    print("XGBoost model loaded successfully.")
    print(f"Model path: {XGBOOST_MODEL_PATH}")

    return model


def get_model_feature_names(model: XGBClassifier) -> list[str]:
    feature_names = getattr(model, "feature_names_in_", None)

    if feature_names is None:
        feature_names = model.get_booster().feature_names

    if feature_names is None or len(feature_names) == 0:
        raise ValueError(
            "The model does not contain feature names. "
            "Feature order must be verified against training."
        )
    
    return list(feature_names)