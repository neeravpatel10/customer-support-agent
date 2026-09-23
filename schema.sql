-- ============================================================================
-- schema.sql  -  The shared database
-- ============================================================================
-- Real, durable, cross-process persistence for customers, orders and tickets
-- that both the main app and billing_server.py read and write over the
-- network.
--
-- RUN IT
--     psql "$DATABASE_URL" -f schema.sql
--     (or: uv run python seed.py, which creates the tables AND seeds data)
-- ============================================================================

CREATE TABLE IF NOT EXISTS customers (
    customer_id  TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    email        TEXT NOT NULL UNIQUE,
    tier         TEXT NOT NULL,
    since        DATE NOT NULL,
    -- Links a customer profile to its Supabase Auth identity (auth.users.id).
    -- Nullable so seeded demo customers can exist before their matching auth
    -- account is created, and so this table stays queryable without ever
    -- joining into Supabase's own auth schema directly.
    auth_user_id UUID UNIQUE
);

CREATE TABLE IF NOT EXISTS orders (
    order_id    TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL REFERENCES customers(customer_id),
    product     TEXT NOT NULL,
    amount      NUMERIC(10, 2) NOT NULL,
    status      TEXT NOT NULL,
    order_date  DATE NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_orders_customer ON orders (customer_id);

-- One table for every kind of ticket/action record this system writes -
-- create_ticket, create_tech_ticket, log_action, and assign_human_agent
-- ALL produce differently-shaped dicts. `entry_type` +
-- JSONB `data` is the real, honest equivalent: typed columns for what
-- this table is actually queried BY (customer_id, recency), JSONB for
-- the payload whose exact shape legitimately differs per tool - the
-- standard pattern for this kind of semi-structured event/audit log,
-- not a shortcut.
CREATE TABLE IF NOT EXISTS tickets (
    entry_id    TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL REFERENCES customers(customer_id),
    entry_type  TEXT NOT NULL,  -- 'ticket' | 'tech_ticket' | 'escalation' | 'action_log' | 'billing_action'
    data        JSONB NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_tickets_customer_created ON tickets (customer_id, created_at DESC);

-- One row per LangGraph thread_id - the index that makes "resume a past
-- conversation" possible. AsyncPostgresSaver (the checkpointer)
-- already durably stores the full message history per thread_id;
-- this table is just "which threads belong to which customer," since the
-- checkpointer itself has no concept of a customer. Every chat session
-- gets a row here, whether or not the agent ever created a formal ticket -
-- matches how real support-chat products (Intercom etc.) treat "the
-- conversation" as the durable unit, not just formally logged tickets.
CREATE TABLE IF NOT EXISTS conversations (
    thread_id       TEXT PRIMARY KEY,
    customer_id     TEXT NOT NULL REFERENCES customers(customer_id),
    model           TEXT NOT NULL,
    title           TEXT NOT NULL,   -- first user message, truncated
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_message_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_conversations_customer ON conversations (customer_id, last_message_at DESC);

-- Support staff - a separate identity from customers, admin-provisioned
-- only (see link_staff_accounts.py), never self-signup. Distinguishes
-- "who can approve a risky action" from "who the action is about" - see
-- hitl.py / api.py's own comments on why a customer approving their own
-- refund defeats the point of the approval gate.
CREATE TABLE IF NOT EXISTS staff (
    staff_id     TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    email        TEXT NOT NULL UNIQUE,
    auth_user_id UUID UNIQUE NOT NULL
);

-- One row per risky-tool pause (process_refund / initiate_return /
-- assign_human_agent - see tools.py's RISKY_TOOLS). Durable and queryable
-- by ANY logged-in staff member - not just an in-memory event visible to
-- whichever single browser tab happens to be watching that one thread's
-- stream.
CREATE TABLE IF NOT EXISTS pending_approvals (
    approval_id  TEXT PRIMARY KEY,
    thread_id    TEXT NOT NULL,
    customer_id  TEXT NOT NULL REFERENCES customers(customer_id),
    action       TEXT NOT NULL,
    args         JSONB NOT NULL,
    message      TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'pending',  -- pending | approved | rejected
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    resolved_at  TIMESTAMPTZ,
    resolved_by  TEXT REFERENCES staff(staff_id)
);

CREATE INDEX IF NOT EXISTS idx_pending_approvals_status ON pending_approvals (status, created_at);
CREATE INDEX IF NOT EXISTS idx_pending_approvals_thread ON pending_approvals (thread_id);
