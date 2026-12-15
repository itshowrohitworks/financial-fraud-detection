# Business service for fraud prediction and database persistence:

from sqlalchemy.orm import Session

from fraud_detection.inference.model_loader import load_xgboost_model
from fraud_detection.inference.predictor import predict_fraud_probability
from fraud_detection.inference.risk_engine import classify_risk

from backend.app.repositories.transaction_repository import (
    TransactionRepository,
)
from backend.app.repositories.prediction_repository import (
    PredictionRepository,
)


class PredictionService:
    MODEL_VERSION = "xgboost-v1"

    def __init__(self):
        self.model = load_xgboost_model()

    @staticmethod
    def _save_prediction(
        db: Session,
        transaction_data: dict,
        model_score: float,
        risk: dict,
    ) -> None:
        transaction = TransactionRepository.create(
            db=db,
            transaction_time=float(transaction_data["Time"]),
            amount=float(transaction_data["Amount"]),
        )

        PredictionRepository.create(
            db=db,
            transaction_id=transaction.id,
            model_score=model_score,
            risk_level=risk["risk_level"],
            recommended_action=risk["recommended_action"],
            model_version=PredictionService.MODEL_VERSION,
        )

    def predict_one(
        self,
        transaction: dict,
        db: Session,
    ) -> dict:
        probabilities = predict_fraud_probability(
            transaction,
            model=self.model,
        )

        probability = float(probabilities[0])
        risk = classify_risk(probability)

        try:
            self._save_prediction(
                db=db,
                transaction_data=transaction,
                model_score=probability,
                risk=risk,
            )
            db.commit()

        except Exception:
            db.rollback()
            raise

        return {
            "fraud_probability": risk["fraud_probability"],
            "fraud_percentage": risk["fraud_percentage"],
            "risk_level": risk["risk_level"],
            "recommended_action": risk["recommended_action"],
        }

    def predict_batch(
        self,
        transactions: list[dict],
        db: Session,
    ) -> list[dict]:
        probabilities = predict_fraud_probability(
            transactions,
            model=self.model,
        )

        results = []

        try:
            for transaction, probability in zip(
                transactions,
                probabilities,
                strict=True,
            ):
                score = float(probability)
                risk = classify_risk(score)

                self._save_prediction(
                    db=db,
                    transaction_data=transaction,
                    model_score=score,
                    risk=risk,
                )

                results.append({
                    "fraud_probability": risk["fraud_probability"],
                    "fraud_percentage": risk["fraud_percentage"],
                    "risk_level": risk["risk_level"],
                    "recommended_action": risk["recommended_action"],
                })

            db.commit()

        except Exception:
            db.rollback()
            raise

        return results


prediction_service = PredictionService()