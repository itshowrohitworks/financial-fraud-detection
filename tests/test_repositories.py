# Integration tests for database repositories:

from sqlalchemy import select

from backend.app.core.database import SessionLocal
from backend.app.models.prediction import Prediction
from backend.app.repositories.prediction_repository import (
    PredictionRepository,
)
from backend.app.repositories.transaction_repository import (
    TransactionRepository,
)


def test_create_transaction_and_prediction():
    with SessionLocal() as db:
        try:
            # Create transaction
            transaction = TransactionRepository.create(
                db=db,
                transaction_time=12345.0,
                amount=250.50,
                transaction_reference="TEST-FRAUD-001",
            )

            # Create associated prediction
            prediction = PredictionRepository.create(
                db=db,
                transaction_id=transaction.id,
                model_score=0.000006,
                risk_level="Low",
                recommended_action="Allow",
                model_version="xgboost-v1",
            )

            # Commit both records together
            db.commit()

            transaction_id = transaction.id
            prediction_id = prediction.id

            # Verify persisted records
            saved_prediction = PredictionRepository.get_by_id(
                db,
                prediction_id,
            )

            assert saved_prediction is not None
            assert saved_prediction.transaction_id == transaction_id
            assert saved_prediction.risk_level == "Low"

            saved_predictions = (
                PredictionRepository.get_by_transaction_id(
                    db,
                    transaction_id,
                )
            )

            assert len(saved_predictions) == 1

        except Exception:
            db.rollback()
            raise

        finally:
            # Remove test records
            if "transaction_id" in locals():
                db.execute(
                    select(Prediction).where(
                        Prediction.transaction_id == transaction_id
                    )
                )
                db.delete(
                    TransactionRepository.get_by_id(db, transaction_id)
                )
                db.commit()