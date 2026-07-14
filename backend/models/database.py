"""
CareFlow AI — Database Models & Setup
SQLModel + SQLite for mock e-commerce order data.
"""

from sqlmodel import SQLModel, Field, create_engine, Session
from typing import Optional
from datetime import date


# ─── Database Models ────────────────────────────────────────

class Order(SQLModel, table=True):
    """Mock e-commerce order record."""
    id: Optional[int] = Field(default=None, primary_key=True)
    order_id: str = Field(index=True, unique=True)
    customer_name: str
    customer_email: str = Field(index=True)
    product: str
    quantity: int = 1
    price: float
    status: str  # pending, shipped, in_transit, delivered, cancelled, returned
    order_date: date
    delivery_date: Optional[date] = None
    return_eligible: bool = True
    return_window_end: Optional[date] = None
    tracking_id: Optional[str] = None


class ConversationLog(SQLModel, table=True):
    """Log of conversations for analytics."""
    id: Optional[int] = Field(default=None, primary_key=True)
    session_id: str = Field(index=True)
    role: str  # user or assistant
    message: str
    intent: Optional[str] = None
    sentiment: Optional[float] = None
    agent_used: Optional[str] = None
    escalated: bool = False
    timestamp: str = ""


# ─── Database Engine ────────────────────────────────────────

DATABASE_URL = "sqlite:///careflow.db"
engine = create_engine(DATABASE_URL, echo=False)


def init_db():
    """Create all database tables."""
    SQLModel.metadata.create_all(engine)


def get_session():
    """Get a database session."""
    with Session(engine) as session:
        yield session


def get_order_by_id(order_id: str) -> Optional[Order]:
    """Look up an order by its order ID."""
    with Session(engine) as session:
        from sqlmodel import select
        statement = select(Order).where(Order.order_id == order_id)
        return session.exec(statement).first()


def get_orders_by_email(email: str) -> list[Order]:
    """Look up all orders for a customer email."""
    with Session(engine) as session:
        from sqlmodel import select
        statement = select(Order).where(Order.customer_email == email)
        return list(session.exec(statement).all())


def log_conversation(
    session_id: str,
    role: str,
    message: str,
    intent: str = None,
    sentiment: float = None,
    agent_used: str = None,
    escalated: bool = False,
):
    """Log a conversation turn for analytics."""
    from datetime import datetime

    with Session(engine) as session:
        log = ConversationLog(
            session_id=session_id,
            role=role,
            message=message,
            intent=intent,
            sentiment=sentiment,
            agent_used=agent_used,
            escalated=escalated,
            timestamp=datetime.utcnow().isoformat(),
        )
        session.add(log)
        session.commit()
