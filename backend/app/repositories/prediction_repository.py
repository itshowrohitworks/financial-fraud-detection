# Database operations for prediction records:

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.models.prediction import Prediction


class PredictionRepository:
    @staticmethod
    def create(
        db: Session,
        transaction_id: int,
        model_score: float,
        risk_level: str,
        recommended_action: str,
        model_version: str,
    ) -> Prediction:
        prediction = Prediction(
            transaction_id=transaction_id,
            model_score=model_score,
            risk_level=risk_level,
            recommended_action=recommended_action,
            model_version=model_version,
        )

        db.add(prediction)
        db.flush()

        return prediction

    @staticmethod
    def get_by_id(
        db: Session,
        prediction_id: int,
    ) -> Prediction | None:
        statement = select(Prediction).where(
            Prediction.id == prediction_id
        )

        return db.scalar(statement)

    @staticmethod
    def get_by_transaction_id(
        db: Session,
        transaction_id: int,
    ) -> list[Prediction]:
        statement = (
            select(Prediction)
            .where(Prediction.transaction_id == transaction_id)
            .order_by(Prediction.predicted_at.desc())
        )

        return list(db.scalars(statement).all())

    @staticmethod
    def get_all(
        db: Session,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Prediction]:
        statement = (
            select(Prediction)
            .order_by(Prediction.id.desc())
            .offset(offset)
            .limit(limit)
        )

        return list(db.scalars(statement).all())