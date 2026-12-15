# Business service for fraud prediction:

from fraud_detection.inference.model_loader import load_xgboost_model
from fraud_detection.inference.predictor import predict_fraud_probability
from fraud_detection.inference.risk_engine import classify_risk


class PredictionService:
    def __init__(self):
        self.model = load_xgboost_model()

    def predict_one(self, transaction: dict) -> dict:
        probabilities = predict_fraud_probability(
            transaction,
            model=self.model,
        )

        probability = float(probabilities[0])

        risk = classify_risk(probability)

        return {
            "fraud_probability": risk["fraud_probability"],
            "fraud_percentage": risk["fraud_percentage"],
            "risk_level": risk["risk_level"],
            "recommended_action": risk["recommended_action"],
        }

    def predict_batch(self, transactions: list[dict]) -> list[dict]:
        probabilities = predict_fraud_probability(
            transactions,
            model=self.model,
        )

        results = []

        for probability in probabilities:
            risk = classify_risk(float(probability))

            results.append({
                "fraud_probability": risk["fraud_probability"],
                "fraud_percentage": risk["fraud_percentage"],
                "risk_level": risk["risk_level"],
                "recommended_action": risk["recommended_action"],
            })

        return results


prediction_service = PredictionService()