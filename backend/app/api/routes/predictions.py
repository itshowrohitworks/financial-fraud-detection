from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from backend.app.core.database import get_db
from backend.app.models.prediction import Prediction
from backend.app.services.prediction_service import prediction_service


router = APIRouter(
    prefix="/predict",
    tags=["Predictions"],
)


# -------------------------
# Request Schemas
# -------------------------

class TransactionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    Time: float = Field(ge=0, allow_inf_nan=False)
    Amount: float = Field(ge=0, allow_inf_nan=False)

    V1: float = Field(allow_inf_nan=False)
    V2: float = Field(allow_inf_nan=False)
    V3: float = Field(allow_inf_nan=False)
    V4: float = Field(allow_inf_nan=False)
    V5: float = Field(allow_inf_nan=False)
    V6: float = Field(allow_inf_nan=False)
    V7: float = Field(allow_inf_nan=False)
    V8: float = Field(allow_inf_nan=False)
    V9: float = Field(allow_inf_nan=False)
    V10: float = Field(allow_inf_nan=False)
    V11: float = Field(allow_inf_nan=False)
    V12: float = Field(allow_inf_nan=False)
    V13: float = Field(allow_inf_nan=False)
    V14: float = Field(allow_inf_nan=False)
    V15: float = Field(allow_inf_nan=False)
    V16: float = Field(allow_inf_nan=False)
    V17: float = Field(allow_inf_nan=False)
    V18: float = Field(allow_inf_nan=False)
    V19: float = Field(allow_inf_nan=False)
    V20: float = Field(allow_inf_nan=False)
    V21: float = Field(allow_inf_nan=False)
    V22: float = Field(allow_inf_nan=False)
    V23: float = Field(allow_inf_nan=False)
    V24: float = Field(allow_inf_nan=False)
    V25: float = Field(allow_inf_nan=False)
    V26: float = Field(allow_inf_nan=False)
    V27: float = Field(allow_inf_nan=False)
    V28: float = Field(allow_inf_nan=False)


class BatchPredictionRequest(BaseModel):
    transactions: list[TransactionRequest] = Field(
        min_length=1,
        max_length=1000,
    )


# -------------------------
# Response Schemas
# -------------------------

class PredictionResponse(BaseModel):
    fraud_probability: float
    fraud_percentage: float
    risk_level: str
    recommended_action: str


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]
    total_transactions: int


class PredictionHistoryResponse(BaseModel):
    id: int
    transaction_id: int
    transaction_time: float
    amount: float
    model_score: float
    risk_level: str
    recommended_action: str
    model_version: str
    predicted_at: object


def serialize_prediction(prediction: Prediction):
    return {
        "id": prediction.id,
        "transaction_id": prediction.transaction_id,
        "transaction_time": prediction.transaction.transaction_time,
        "amount": float(prediction.transaction.amount),
        "model_score": float(prediction.model_score),
        "risk_level": prediction.risk_level,
        "recommended_action": prediction.recommended_action,
        "model_version": prediction.model_version,
        "predicted_at": prediction.predicted_at,
    }


# -------------------------
# Prediction Endpoints
# -------------------------

@router.post("/", response_model=PredictionResponse)
def predict_transaction(
    transaction: TransactionRequest,
    db: Session = Depends(get_db),
):
    return prediction_service.predict_one(
        transaction.model_dump(),
        db=db,
    )


@router.post(
    "/batch",
    response_model=BatchPredictionResponse,
)
def predict_batch(
    request: BatchPredictionRequest,
    db: Session = Depends(get_db),
):
    transactions = [
        transaction.model_dump()
        for transaction in request.transactions
    ]

    results = prediction_service.predict_batch(
        transactions,
        db=db,
    )

    return {
        "predictions": results,
        "total_transactions": len(results),
    }


# -------------------------
# Prediction History
# -------------------------

@router.get(
    "/history",
    response_model=list[PredictionHistoryResponse],
)
def get_prediction_history(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    risk_level: str | None = Query(default=None),
    model_version: str | None = Query(default=None),
    db: Session = Depends(get_db),
):
    statement = (
        select(Prediction)
        .options(joinedload(Prediction.transaction))
        .order_by(Prediction.id.desc())
        .limit(limit)
        .offset(offset)
    )

    if risk_level:
        statement = statement.where(
            Prediction.risk_level == risk_level.capitalize()
        )

    if model_version:
        statement = statement.where(
            Prediction.model_version == model_version
        )

    predictions = db.scalars(statement).all()

    return [
        serialize_prediction(prediction)
        for prediction in predictions
    ]


@router.get(
    "/history/{prediction_id}",
    response_model=PredictionHistoryResponse,
)
def get_prediction_by_id(
    prediction_id: int,
    db: Session = Depends(get_db),
):
    statement = (
        select(Prediction)
        .options(joinedload(Prediction.transaction))
        .where(Prediction.id == prediction_id)
    )

    prediction = db.scalar(statement)

    if prediction is None:
        raise HTTPException(
            status_code=404,
            detail="Prediction not found.",
        )

    return serialize_prediction(prediction)