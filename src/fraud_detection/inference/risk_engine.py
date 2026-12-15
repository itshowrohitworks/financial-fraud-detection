# Convert fraud probabilities into risk categories:

def classify_risk(probability: float) -> dict:
    if not 0.0 <= probability <= 1.0:
        raise ValueError("Probability must be between 0 and 1.")

    if probability < 0.10:
        level = "Low"
        action = "Allow transaction"

    elif probability < 0.30:
        level = "Medium"
        action = "Monitor transaction"

    elif probability < 0.70:
        level = "High"
        action = "Additional verification recommended"

    else:
        level = "Critical"
        action = "Flag for immediate review"

    return {
        "fraud_probability": round(probability, 6),
        "fraud_percentage": round(probability * 100, 2),
        "risk_level": level,
        "recommended_action": action,
    }