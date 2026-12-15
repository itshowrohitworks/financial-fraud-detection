# Health-check endpoints:

from fastapi import APIRouter


router = APIRouter(
    prefix="/health",
    tags=["Health"],
)


@router.get("/")
def health_check():
    return {
        "status": "healthy",
        "service": "Financial Fraud Detection API",
        "message": "API is operational.",
    }