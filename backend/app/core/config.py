# Application configuration for the fraud detection API:

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Financial Fraud Detection API"
    app_version: str = "1.0.0"
    app_description: str = (
        "REST API for detecting potentially fraudulent transactions."
    )

    api_v1_prefix: str = "/api/v1"

    # Database configuration
    database_url: str | None = None

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()