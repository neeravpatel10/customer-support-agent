r"""
============================================================================
 link_demo_accounts.py  -  Create + link Supabase Auth demo logins
============================================================================

Creates a real Supabase Auth user (pre-confirmed, no email round-trip
needed) for each seeded customer, via the Auth ADMIN API - which needs the
service_role key, never the anon key (the service_role key can create
users without email confirmation and bypasses row-level security; it must
never reach the frontend or a public repo - .env only, gitignored).

Then links each new auth user's id back into customers.auth_user_id, so
auth.py's get_customer_by_auth_id can find the right profile at login.

RUN IT
    uv run python seed.py               # customers/orders must exist first
    uv run python link_demo_accounts.py

DEMO LOGINS THIS CREATES
    Every account below gets the password in DEMO_PASSWORD (set it in .env).
    alex.r@example.com     (C001, premium)
    sam.c@example.com      (C002, standard)
    jordan.k@example.com   (C003, enterprise)
    priya.s@example.com    (C004, standard)
    marcus.w@example.com   (C005, premium)
    elena.p@example.com    (C006, enterprise)
    tomas.i@example.com    (C007, standard)
    nina.o@example.com     (C008, premium)
    wei.z@example.com      (C009, standard)
    liam.o@example.com     (C010, enterprise)
    neerav@example.com     (C011, enterprise)
    praveen@example.com    (C012, premium)
    rajiv@example.com      (C013, standard)
    suprith@example.com    (C014, premium)
============================================================================
"""

import asyncio
import os
import sys

import httpx
from dotenv import load_dotenv

load_dotenv()

import db  # noqa: E402

SUPABASE_URL = os.environ["SUPABASE_URL"].rstrip("/")
SERVICE_ROLE_KEY = os.environ["SUPABASE_SERVICE_ROLE_KEY"]
DEMO_PASSWORD = os.environ.get("DEMO_PASSWORD")
if not DEMO_PASSWORD:
    sys.exit("DEMO_PASSWORD is not set. Add it to .env (see .env.example).")

DEMO_ACCOUNTS = [
    ("C001", "alex.r@example.com"),
    ("C002", "sam.c@example.com"),
    ("C003", "jordan.k@example.com"),
    ("C004", "priya.s@example.com"),
    ("C005", "marcus.w@example.com"),
    ("C006", "elena.p@example.com"),
    ("C007", "tomas.i@example.com"),
    ("C008", "nina.o@example.com"),
    ("C009", "wei.z@example.com"),
    ("C010", "liam.o@example.com"),
    ("C011", "neerav@example.com"),
    ("C012", "praveen@example.com"),
    ("C013", "rajiv@example.com"),
    ("C014", "suprith@example.com"),
]


async def _admin_create_user(client: httpx.AsyncClient, email: str, password: str) -> dict:
    resp = await client.post(
        f"{SUPABASE_URL}/auth/v1/admin/users",
        headers={
            "apikey": SERVICE_ROLE_KEY,
            "Authorization": f"Bearer {SERVICE_ROLE_KEY}",
            "Content-Type": "application/json",
        },
        json={"email": email, "password": password, "email_confirm": True},
    )
    body = resp.json()
    if resp.status_code >= 400:
        # EXAMPLE: re-running this script when the user already exists -
        # not a real error, just "already linked," see main()'s handling.
        if "already been registered" in str(body).lower() or "email_exists" in str(body).lower():
            return {"_already_exists": True}
        raise RuntimeError(f"{resp.status_code}: {body}")
    return body


async def main() -> None:
    async with httpx.AsyncClient(timeout=10.0) as client:
        for customer_id, email in DEMO_ACCOUNTS:
            customer = await db.get_customer(customer_id)
            if customer is None:
                print(f"SKIP {customer_id}: not seeded yet - run seed.py first")
                continue
            if customer["auth_user_id"]:
                print(f"SKIP {customer_id}: already linked to {customer['auth_user_id']}")
                continue

            result = await _admin_create_user(client, email, DEMO_PASSWORD)
            if result.get("_already_exists"):
                print(f"WARN {customer_id}: auth user for {email} already exists but wasn't linked - "
                      f"link it manually or delete it in the Supabase dashboard and re-run")
                continue

            auth_user_id = result["id"]
            async with db._pool.connection() as conn:
                async with conn.cursor() as cur:
                    await cur.execute(
                        "UPDATE customers SET auth_user_id = %s WHERE customer_id = %s",
                        (auth_user_id, customer_id),
                    )
            print(f"OK {customer_id}: linked to {email} ({auth_user_id})")

    print("\nDemo logins ready (password: DEMO_PASSWORD from .env):")
    for customer_id, email in DEMO_ACCOUNTS:
        print(f"  {email}   ({customer_id})")


if __name__ == "__main__":
    if sys.platform == "win32":
        import asyncio as _asyncio
        # /!\ psycopg's async mode cannot run on Windows' default
        #     ProactorEventLoop - see db.py callers. Deprecated in 3.16 but
        #     still the only fix that works regardless of how this script
        #     is launched (psycopg's own recommendation for Windows).
        _asyncio.set_event_loop_policy(_asyncio.WindowsSelectorEventLoopPolicy())

    async def _run():
        await db.open_pool()
        try:
            await main()
        finally:
            await db.close_pool()

    asyncio.run(_run())
