# API endpoints for fraud predictions:

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from backend.app.core.database import get_db
from backend.app.services.prediction_service import prediction_service


router = APIRouter(
    prefix="/predict",
    tags=["Predictions"],
)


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


class PredictionResponse(BaseModel):
    fraud_probability: float
    fraud_percentage: float
    risk_level: str
    recommended_action: str


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]
    total_transactions: int


@router.post("/", response_model=PredictionResponse)
def predict_transaction(
    transaction: TransactionRequest,
    db: Session = Depends(get_db),
):
    result = prediction_service.predict_one(
        transaction.model_dump(),
        db=db,
    )

    return result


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