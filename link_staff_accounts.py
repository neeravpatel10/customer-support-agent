r"""
============================================================================
 link_staff_accounts.py  -  Create + link Supabase Auth support-agent logins
============================================================================

Support staff are a SEPARATE identity from customers (see schema.sql's
`staff` table and auth.py's get_current_agent) - a customer session, even a
valid one, can never approve its own risky action, because the approver
has to be someone other than the person the action benefits. Staff
accounts are admin-provisioned only: there is no signup form, no public
endpoint that creates a row in the `staff` table. This script IS that
provisioning step - the same idea as link_demo_accounts.py (create a real
Supabase Auth user, then link its id into our own table), just for staff
instead of customers.

RUN IT
    uv run python link_staff_accounts.py

DEMO LOGINS THIS CREATES
    agent.morgan@example.com   (S001, Morgan Reyes)
    Its password is the one in STAFF_PASSWORD (set it in .env).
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
STAFF_PASSWORD = os.environ.get("STAFF_PASSWORD")
if not STAFF_PASSWORD:
    sys.exit("STAFF_PASSWORD is not set. Add it to .env (see .env.example).")

STAFF_ACCOUNTS = [
    ("S001", "Morgan Reyes", "agent.morgan@example.com"),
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


async def _get_staff(staff_id: str) -> dict | None:
    async with db._pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                "SELECT staff_id, name, email, auth_user_id FROM staff WHERE staff_id = %s",
                (staff_id,),
            )
            return await cur.fetchone()


async def main() -> None:
    async with httpx.AsyncClient(timeout=10.0) as client:
        for staff_id, name, email in STAFF_ACCOUNTS:
            existing = await _get_staff(staff_id)
            if existing:
                print(f"SKIP {staff_id}: already linked to {existing['auth_user_id']}")
                continue

            result = await _admin_create_user(client, email, STAFF_PASSWORD)
            if result.get("_already_exists"):
                print(f"WARN {staff_id}: auth user for {email} already exists but wasn't linked - "
                      f"link it manually or delete it in the Supabase dashboard and re-run")
                continue

            auth_user_id = result["id"]
            await db.create_staff(staff_id, name, email, auth_user_id)
            print(f"OK {staff_id}: linked to {email} ({auth_user_id})")

    print("\nDemo agent logins ready (password: STAFF_PASSWORD from .env):")
    for staff_id, name, email in STAFF_ACCOUNTS:
        print(f"  {email}   ({staff_id}, {name})")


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
