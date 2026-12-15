# Database engine, ORM base and session management:

from collections.abc import Generator

from sqlalchemy import create_engine,event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from backend.app.core.config import settings


if not settings.database_url:
    raise RuntimeError(
        "DATABASE_URL is not configured. Check your .env file."
    )


engine = create_engine(
    settings.database_url,
    pool_pre_ping=True,
    pool_size=5,
    max_overflow=10,
    pool_recycle=1800,
)


@event.listens_for(engine, "connect")
def configure_new_connection(dbapi_connection, connection_record):
    with dbapi_connection.cursor() as cursor:
        cursor.execute("SET DateStyle TO ISO, YMD")
        cursor.execute("SET TIME ZONE 'UTC'")


@event.listens_for(engine, "checkout")
def configure_pooled_connection(
    dbapi_connection,
    connection_record,
    connection_proxy,
):
    with dbapi_connection.cursor() as cursor:
        cursor.execute("SET DateStyle TO ISO, YMD")
        cursor.execute("SET TIME ZONE 'UTC'")

# Create a reusable database session factory.
SessionLocal = sessionmaker(
    bind=engine,
    class_=Session,
    autocommit=False,
    autoflush=False,
    expire_on_commit=False,
)


# Base class for all SQLAlchemy ORM models.
class Base(DeclarativeBase):
    pass


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()

    try:
        yield db
    finally:
        db.close()