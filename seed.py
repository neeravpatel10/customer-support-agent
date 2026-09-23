r"""
============================================================================
 seed.py  -  Populate customers/orders with real data
============================================================================

Seeds the customers/orders that both tools.py and billing_server.py query
live. Dates are computed RELATIVE TO TODAY at seed time, because a fixed date
would eventually drift past the 15-day refund window. The data is written
once, at seed time - re-run this script before a demo if the refund-window
scenarios need to land inside the window again.

RUN IT
    uv run python seed.py            # creates tables if missing, seeds data
    uv run python seed.py --reset    # drops and recreates tables first
============================================================================
"""

import asyncio
import sys
from datetime import datetime, timedelta, timezone

from dotenv import load_dotenv

load_dotenv()

import psycopg  # noqa: E402

import db  # noqa: E402 - must come after load_dotenv(), db.py reads DATABASE_URL at import time


def _days_ago(n: int) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=n)).strftime("%Y-%m-%d")


CUSTOMERS = [
    ("C001", "Alex Rivera", "alex.r@example.com", "premium", "2022-03-15"),
    ("C002", "Sam Chen", "sam.c@example.com", "standard", "2023-08-01"),
    ("C003", "Jordan Kim", "jordan.k@example.com", "enterprise", "2021-01-10"),
    ("C004", "Priya Sharma", "priya.s@example.com", "standard", "2023-11-20"),
    ("C005", "Marcus Webb", "marcus.w@example.com", "premium", "2020-06-05"),
    ("C006", "Elena Petrova", "elena.p@example.com", "enterprise", "2019-09-12"),
    ("C007", "Tomas Ibarra", "tomas.i@example.com", "standard", "2024-02-28"),
    ("C008", "Nina Osei", "nina.o@example.com", "premium", "2022-12-01"),
    ("C009", "Wei Zhang", "wei.z@example.com", "standard", "2023-05-17"),
    ("C010", "Liam O'Brien", "liam.o@example.com", "enterprise", "2021-07-22"),
    ("C011", "Neerav Patel", "neerav@example.com", "enterprise", "2020-01-15"),
    ("C012", "Praveen Kumar", "praveen@example.com", "premium", "2022-04-10"),
    ("C013", "Rajiv Menon", "rajiv@example.com", "standard", "2023-09-02"),
    ("C014", "Suprith Rao", "suprith@example.com", "premium", "2021-11-28"),
]

ORDERS = [
    # C001 - refund-window edge cases
    ("ORD-1001", "C001", "Pro Plan — Annual", 299.00, "delivered", _days_ago(240)),
    ("ORD-1002", "C001", "Add-on Storage 500GB", 49.00, "active", _days_ago(120)),
    ("ORD-1003", "C001", "Pro Plan — Annual", 299.00, "pending", _days_ago(10)),   # < 15d: full refund
    ("ORD-2001", "C002", "Starter Plan — Monthly", 29.00, "delivered", _days_ago(5)),  # < 14d: return-eligible
    ("ORD-3001", "C003", "Enterprise Plan", 999.00, "active", _days_ago(365)),
    ("ORD-3002", "C003", "Priority Support", 199.00, "active", _days_ago(180)),
    # C004 - standard tier, one return-eligible order, one long-active add-on
    ("ORD-4001", "C004", "Starter Plan — Monthly", 29.00, "delivered", _days_ago(3)),   # < 14d: return-eligible
    ("ORD-4002", "C004", "Add-on Storage 100GB", 19.00, "active", _days_ago(45)),
    # C005 - premium tier, one full-refund window, one 50%-refund window
    ("ORD-5001", "C005", "Pro Plan — Annual", 299.00, "delivered", _days_ago(200)),
    ("ORD-5002", "C005", "Priority Support", 199.00, "pending", _days_ago(8)),          # < 15d: full refund
    ("ORD-5003", "C005", "Add-on Storage 500GB", 49.00, "active", _days_ago(60)),
    # C006 - enterprise tier, one 50%-refund window (15-30d), one long-active
    ("ORD-6001", "C006", "Enterprise Plan", 999.00, "active", _days_ago(400)),
    ("ORD-6002", "C006", "Enterprise Plan", 999.00, "delivered", _days_ago(20)),        # 15-30d: 50% refund
    ("ORD-6003", "C006", "Priority Support", 199.00, "active", _days_ago(90)),
    # C007 - brand-new standard customer, one very recent order
    ("ORD-7001", "C007", "Starter Plan — Monthly", 29.00, "delivered", _days_ago(1)),   # < 14d: return-eligible
    # C008 - premium tier, one active plan, one full-refund window
    ("ORD-8001", "C008", "Pro Plan — Annual", 299.00, "active", _days_ago(150)),
    ("ORD-8002", "C008", "Add-on Storage 500GB", 49.00, "pending", _days_ago(12)),      # < 15d: full refund
    # C009 - standard tier, one order OUTSIDE the return window (negative test case)
    ("ORD-9001", "C009", "Starter Plan — Monthly", 29.00, "delivered", _days_ago(20)),  # > 14d: NOT return-eligible
    # C010 - enterprise tier, one long-active plan, one return-eligible order
    ("ORD-10001", "C010", "Enterprise Plan", 999.00, "active", _days_ago(500)),
    ("ORD-10002", "C010", "Priority Support", 199.00, "delivered", _days_ago(6)),       # < 14d: return-eligible
    # C011 - Neerav, enterprise tier, long-tenured, one recent full-refund-window order
    ("ORD-11001", "C011", "Enterprise Plan", 999.00, "active", _days_ago(600)),
    ("ORD-11002", "C011", "Priority Support", 199.00, "pending", _days_ago(7)),         # < 15d: full refund
    # C012 - Praveen, premium tier, one 50%-refund window order
    ("ORD-12001", "C012", "Pro Plan — Annual", 299.00, "active", _days_ago(300)),
    ("ORD-12002", "C012", "Add-on Storage 500GB", 49.00, "delivered", _days_ago(22)),   # 15-30d: 50% refund
    # C013 - Rajiv, standard tier, one return-eligible order
    ("ORD-13001", "C013", "Starter Plan — Monthly", 29.00, "delivered", _days_ago(4)),  # < 14d: return-eligible
    # C014 - Suprith, premium tier, one active + one outside-return-window order
    ("ORD-14001", "C014", "Pro Plan — Annual", 299.00, "active", _days_ago(180)),
    ("ORD-14002", "C014", "Add-on Storage 100GB", 19.00, "delivered", _days_ago(30)),   # > 14d: NOT return-eligible
]


async def main() -> None:
    reset = "--reset" in sys.argv

    with psycopg.connect(db.DATABASE_URL, prepare_threshold=None) as conn:
        with conn.cursor() as cur:
            if reset:
                cur.execute("DROP TABLE IF EXISTS tickets, conversations, orders, customers CASCADE;")
            with open("schema.sql") as f:
                cur.execute(f.read())
        conn.commit()

        with conn.cursor() as cur:
            for customer_id, name, email, tier, since in CUSTOMERS:
                cur.execute(
                    """INSERT INTO customers (customer_id, name, email, tier, since)
                       VALUES (%s, %s, %s, %s, %s)
                       ON CONFLICT (customer_id) DO UPDATE
                           SET name = EXCLUDED.name, email = EXCLUDED.email,
                               tier = EXCLUDED.tier, since = EXCLUDED.since""",
                    (customer_id, name, email, tier, since),
                )
            for order_id, customer_id, product, amount, status, order_date in ORDERS:
                cur.execute(
                    """INSERT INTO orders (order_id, customer_id, product, amount, status, order_date)
                       VALUES (%s, %s, %s, %s, %s, %s)
                       ON CONFLICT (order_id) DO UPDATE
                           SET product = EXCLUDED.product, amount = EXCLUDED.amount,
                               status = EXCLUDED.status, order_date = EXCLUDED.order_date""",
                    (order_id, customer_id, product, amount, status, order_date),
                )
        conn.commit()

    print(f"Seeded {len(CUSTOMERS)} customers, {len(ORDERS)} orders.")
    print("Run link_demo_accounts.py next to create+link Supabase Auth demo logins.")


if __name__ == "__main__":
    asyncio.run(main())
