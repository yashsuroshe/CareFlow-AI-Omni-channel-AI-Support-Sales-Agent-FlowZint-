"""
CareFlow AI — Database Seeder
Loads mock order data from seed_orders.json into SQLite.
"""

import json
import os
from datetime import date
from sqlmodel import Session
from models.database import engine, init_db, Order


def parse_date(d: str | None) -> date | None:
    """Parse ISO date string to date object."""
    if d is None:
        return None
    return date.fromisoformat(d)


def seed_orders():
    """Load orders from JSON and insert into database."""
    init_db()

    data_path = os.path.join(os.path.dirname(__file__), "seed_orders.json")
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    with Session(engine) as session:
        # Check if already seeded
        from sqlmodel import select
        existing = session.exec(select(Order)).first()
        if existing:
            print(f"Database already seeded. Skipping.")
            return

        for item in data["orders"]:
            order = Order(
                order_id=item["order_id"],
                customer_name=item["customer_name"],
                customer_email=item["customer_email"],
                product=item["product"],
                quantity=item["quantity"],
                price=item["price"],
                status=item["status"],
                order_date=parse_date(item["order_date"]),
                delivery_date=parse_date(item.get("delivery_date")),
                return_eligible=item["return_eligible"],
                return_window_end=parse_date(item.get("return_window_end")),
                tracking_id=item.get("tracking_id"),
            )
            session.add(order)

        session.commit()
        print(f"Seeded {len(data['orders'])} orders into database.")


if __name__ == "__main__":
    seed_orders()
