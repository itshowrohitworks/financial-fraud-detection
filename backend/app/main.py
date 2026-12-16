
# Main entry point for the Financial Fraud Detection API

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.core.config import settings
from backend.app.api.routes.health import router as health_router
from backend.app.api.routes.predictions import router as prediction_router

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=settings.app_description,
)

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["Root"])
def root():
    return {
        "message": "Financial Fraud Detection API is running.",
        "version": settings.app_version,
        "docs": "/docs",
    }


# Health Check
app.include_router(
    health_router,
    prefix=settings.api_v1_prefix,
)

# Prediction Endpoints
app.include_router(
    prediction_router,
    prefix=settings.api_v1_prefix,
)