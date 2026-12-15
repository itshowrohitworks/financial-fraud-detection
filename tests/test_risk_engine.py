import pytest

from fraud_detection.inference.risk_engine import classify_risk


@pytest.mark.parametrize(
    "probability, expected",
    [
        (0.05, "Low"),
        (0.15, "Medium"),
        (0.50, "High"),
        (0.90, "Critical"),
    ],
)
def test_risk_classification(probability, expected):
    result = classify_risk(probability)
    assert result["risk_level"] == expected


@pytest.mark.parametrize("probability", [-0.1, 1.1])
def test_invalid_probability(probability):
    with pytest.raises(ValueError):
        classify_risk(probability)