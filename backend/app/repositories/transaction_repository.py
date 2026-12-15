# Database operations for transaction records:

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.models.transaction import Transaction


class TransactionRepository:
    @staticmethod
    def create(
        db: Session,
        transaction_time: float,
        amount: float,
        transaction_reference: str | None = None,
    ) -> Transaction:
        transaction = Transaction(
            transaction_time=transaction_time,
            amount=amount,
            transaction_reference=transaction_reference,
        )

        db.add(transaction)
        db.flush()

        return transaction

    @staticmethod
    def get_by_id(
        db: Session,
        transaction_id: int,
    ) -> Transaction | None:
        statement = select(Transaction).where(
            Transaction.id == transaction_id
        )

        return db.scalar(statement)

    @staticmethod
    def get_by_reference(
        db: Session,
        transaction_reference: str,
    ) -> Transaction | None:
        statement = select(Transaction).where(
            Transaction.transaction_reference == transaction_reference
        )

        return db.scalar(statement)

    @staticmethod
    def get_all(
        db: Session,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Transaction]:
        statement = (
            select(Transaction)
            .order_by(Transaction.id.desc())
            .offset(offset)
            .limit(limit)
        )

        return list(db.scalars(statement).all())