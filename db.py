r"""
============================================================================
 db.py  -  Shared Postgres access
============================================================================

WHY A REAL DATABASE
    tools.py (in the main app's process) and billing_server.py (a separate
    process) need the same customers, orders and ticket records, and two
    processes cannot share a Python dict or an in-memory store. Both import
    this file and independently connect to the SAME Postgres database over
    the network - that is what "shared data" means for two separate
    processes.

WHY prepare_threshold=None
    Supabase's connection pooler (Supavisor), in the TRANSACTION mode this
    project uses (port 6543, the mode recommended for API traffic), can
    hand a logical connection to a DIFFERENT backend Postgres connection
    between statements. A server-side prepared statement created on one
    backend connection may not exist on the next one psycopg is silently
    handed - without this, queries intermittently fail under concurrent
    load with a "prepared statement does not exist" error. Real, documented
    issue (supabase/supabase#39227), not a hypothetical edge case. Setting
    prepare_threshold=None disables psycopg's server-side prepared
    statements entirely, which is the standard fix for exactly this pooler
    shape.

CONNECTION MATH
    Two separate processes hit this database: the main app (this pool,
    DB_POOL_MAX_SIZE connections) AND, separately, api.py's own
    AsyncPostgresSaver checkpointer pool. billing_server.py, in its OWN
    process, opens its OWN pool via this same db.py (another
    DB_POOL_MAX_SIZE connections). None of these three pools know about
    each other or share connections - that is the actual cost of a
    multi-process architecture, made visible instead of hidden. Kept small
    (default 5) specifically so 3 pools x 5 connections = 15 stays
    comfortably under Supabase's free-tier 200 pooler-connection cap even
    before accounting for `uvicorn --reload`'s tendency to leave old worker
    processes alive.

RUN IT
    Needs DATABASE_URL in .env (Supabase Transaction pooler connection
    string, port 6543). See schema.sql / seed.py to create and populate
    the tables this file queries.
============================================================================
"""

import os

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

DATABASE_URL = os.environ["DATABASE_URL"]

_pool = AsyncConnectionPool(
    DATABASE_URL,
    min_size=1,
    max_size=int(os.environ.get("DB_POOL_MAX_SIZE", "5")),
    kwargs={"row_factory": dict_row, "prepare_threshold": None},
    open=False,
)


async def open_pool() -> None:
    """Call once at process startup (api.py's lifespan / billing_server.py's own startup)."""
    await _pool.open(wait=True)


async def close_pool() -> None:
    """Call once at process shutdown."""
    await _pool.close()


# ── Customers / Orders ───────────────────────────────────────────────────────

async def get_customer(customer_id: str) -> dict | None:
    """EXAMPLE: get_customer("C001") -> {"customer_id": "C001", "name": "Alex Rivera", ...}"""
    async with _pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                "SELECT customer_id, name, email, tier, since, auth_user_id FROM customers WHERE customer_id = %s",
                (customer_id,),
            )
            return await cur.fetchone()


async def get_customer_by_auth_id(auth_user_id: str) -> dict | None:
    """Looks up the customer profile behind a Supabase Auth session - this is
    how a verified JWT (which only proves an auth_user_id) turns into a
    customer_id the rest of the system already understands."""
    async with _pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                "SELECT customer_id, name, email, tier, since, auth_user_id FROM customers WHERE auth_user_id = %s",
                (auth_user_id,),
            )
            return await cur.fetchone()


async def create_customer(name: str, email: str, auth_user_id: str, tier: str = "standard") -> dict:
    """Creates a brand-new customer profile at signup, linked to its Supabase
    Auth identity. customer_id is generated as the next C-number after
    whatever's already seeded (C001-C003 from seed.py) - EXAMPLE: the 4th
    customer ever created gets "C004", regardless of signup order across
    restarts, since it's derived from a live COUNT, not a fixed offset."""
    async with _pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute("SELECT COUNT(*) AS n FROM customers")
            n = (await cur.fetchone())["n"]
            customer_id = f"C{n + 1:03d}"
            await cur.execute(
                """INSERT INTO customers (customer_id, name, email, tier, since, auth_user_id)
                   VALUES (%s, %s, %s, %s, CURRENT_DATE, %s)
                   RETURNING customer_id, name, email, tier, since, auth_user_id""",
                (customer_id, name, email, tier, auth_user_id),
            )
            return await cur.fetchone()


async def get_orders_for_customer(customer_id: str) -> list[dict]:
    """EXAMPLE: get_orders_for_customer("C001") -> [{"order_id": "ORD-1001", ...}, ...]"""
    async with _pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """SELECT order_id, customer_id, product, amount, status, order_date
                   FROM orders WHERE customer_id = %s ORDER BY order_date DESC""",
                (customer_id,),
            )
            return await cur.fetchall()


async def get_order(order_id: str) -> dict | None:
    """EXAMPLE: get_order("ORD-1003") -> {"order_id": "ORD-1003", "customer_id": "C001", ...}"""
    async with _pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """SELECT order_id, customer_id, product, amount, status, order_date
                   FROM orders WHERE order_id = %s""",
                (order_id,),
            )
            return await cur.fetchone()


# ── Tickets (real persistence - reads AND writes) ───────────────────────────

async def create_ticket_entry(entry_id: str, customer_id: str, entry_type: str, data: dict) -> None:
    """Writes one ticket/action/escalation record. Same table, any entry_type -
    see schema.sql's own comment for why one JSONB-backed table covers every
    shape create_ticket/create_tech_ticket/log_action/assign_human_agent
    (and billing_server.py's own log_action) produce."""
    async with _pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """INSERT INTO tickets (entry_id, customer_id, entry_type, data)
                   VALUES (%s, %s, %s, %s)""",
                (entry_id, customer_id, entry_type, Jsonb(data)),
            )


async def get_tickets_for_customer(customer_id: str) -> list[dict]:
    """Returns every ticket/action/escalation record for a customer, newest
    first. Each item is the
    original `data` dict this tool wrote, unchanged, plus the row's own
    `entry_id` - the table's real primary key, distinct from the
    `ticket_id`/`escalation_id` fields `data` itself carries (an
    escalation row's `data.ticket_id` points at the ORIGINAL ticket it
    escalated, not at this row - `entry_id` is what's actually unique per
    row, which api.py's response needs for the frontend to key list items
    by)."""
    async with _pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                "SELECT entry_id, entry_type, data, created_at FROM tickets WHERE customer_id = %s ORDER BY created_at DESC",
                (customer_id,),
            )
            return await cur.fetchall()


# ── Conversations (resumable chat threads - the sidebar's data) ────────────

async def create_conversation(thread_id: str, customer_id: str, model: str, title: str) -> None:
    """One row per NEW thread_id, written the first time a customer sends a
    message on it. `title` is the first user message, truncated - shown in
    the sidebar so a customer can recognize which conversation is which."""
    async with _pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """INSERT INTO conversations (thread_id, customer_id, model, title)
                   VALUES (%s, %s, %s, %s)""",
                (thread_id, customer_id, model, title[:120]),
            )


async def touch_conversation(thread_id: str) -> None:
    """Bumps last_message_at so the sidebar can sort by recency. Called on
    every turn after the first, not just conversation creation."""
    async with _pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                "UPDATE conversations SET last_message_at = now() WHERE thread_id = %s",
                (thread_id,),
            )


async def get_conversation(thread_id: str) -> dict | None:
    """Used to verify OWNERSHIP before resuming a thread - see api.py's
    /chat handler. Without this check, a customer who guesses or is handed
    someone else's thread_id could resume THEIR conversation and read their
    history. A UUID is hard to guess, but "hard to guess" is not the same
    security property as "verified belongs to this customer" - this
    function is what makes it the latter."""
    async with _pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                "SELECT thread_id, customer_id, model, title, created_at, last_message_at FROM conversations WHERE thread_id = %s",
                (thread_id,),
            )
            return await cur.fetchone()


async def list_conversations(customer_id: str) -> list[dict]:
    """EXAMPLE: list_conversations("C001") -> [{"thread_id": "...", "title": "What's my order status?", ...}, ...]
    newest first - this is the sidebar's data source."""
    async with _pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """SELECT thread_id, model, title, created_at, last_message_at
                   FROM conversations WHERE customer_id = %s ORDER BY last_message_at DESC""",
                (customer_id,),
            )
            return await cur.fetchall()


async def delete_conversation(thread_id: str) -> None:
    """Removes the conversations row only - NOT the checkpointer's own
    message history for this thread_id (checkpoints/checkpoint_blobs/
    checkpoint_writes tables, owned by AsyncPostgresSaver). api.py's
    delete endpoint calls both this AND app.state.checkpointer.adelete_thread(
    thread_id) so a deleted conversation leaves no data behind in either
    place, not just disappears from the sidebar list."""
    async with _pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute("DELETE FROM conversations WHERE thread_id = %s", (thread_id,))


# ── Staff (support agents - a separate identity from customers) ────────────

async def get_staff_by_auth_id(auth_user_id: str) -> dict | None:
    """The staff equivalent of get_customer_by_auth_id - turns a verified
    Supabase Auth session into a staff identity, or None if this auth user
    isn't staff (most auth users won't be - staff is a small, admin-
    provisioned table, not something a customer signup can ever create a
    row in)."""
    async with _pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                "SELECT staff_id, name, email, auth_user_id FROM staff WHERE auth_user_id = %s",
                (auth_user_id,),
            )
            return await cur.fetchone()


async def create_staff(staff_id: str, name: str, email: str, auth_user_id: str) -> dict:
    """Used only by link_staff_accounts.py - never by a customer-facing
    endpoint. There is no self-signup path into this table; every row is
    created by someone running this script directly against the
    database."""
    async with _pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """INSERT INTO staff (staff_id, name, email, auth_user_id)
                   VALUES (%s, %s, %s, %s)
                   RETURNING staff_id, name, email, auth_user_id""",
                (staff_id, name, email, auth_user_id),
            )
            return await cur.fetchone()


# ── Pending approvals (the real, durable, cross-customer approval queue) ───

async def create_pending_approval(approval_id: str, thread_id: str, customer_id: str, action: str, args: dict, message: str) -> None:
    """Written by _emit_result (api.py) the moment halt_on_risky_tools
    pauses a thread - this is what makes the pending action visible on the
    staff dashboard, not just to whichever single browser happened to be
    watching that thread's own stream."""
    async with _pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """INSERT INTO pending_approvals (approval_id, thread_id, customer_id, action, args, message)
                   VALUES (%s, %s, %s, %s, %s, %s)""",
                (approval_id, thread_id, customer_id, action, Jsonb(args), message),
            )


async def get_pending_approval(approval_id: str) -> dict | None:
    async with _pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """SELECT approval_id, thread_id, customer_id, action, args, message, status, created_at
                   FROM pending_approvals WHERE approval_id = %s""",
                (approval_id,),
            )
            return await cur.fetchone()


async def list_pending_approvals() -> list[dict]:
    """The staff dashboard's data source - every currently-pending
    approval, across every customer, oldest first (first come, first
    served, matching how a real support queue works)."""
    async with _pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """SELECT approval_id, thread_id, customer_id, action, args, message, created_at
                   FROM pending_approvals WHERE status = 'pending' ORDER BY created_at ASC"""
            )
            return await cur.fetchall()


async def resolve_pending_approval(approval_id: str, status: str, resolved_by: str) -> None:
    """status is 'approved' or 'rejected'. Only ever called after the
    underlying LangGraph thread has actually been resumed - see api.py's
    agent-approve/reject endpoints."""
    async with _pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """UPDATE pending_approvals
                   SET status = %s, resolved_at = now(), resolved_by = %s
                   WHERE approval_id = %s""",
                (status, resolved_by, approval_id),
            )
