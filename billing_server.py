r"""
============================================================================
 billing_server.py  -  The billing MCP server
============================================================================

WHAT THIS FILE DOES
    The MCP server for the billing tools, reached over
    the network from the main app's own process (see api.py/mcp_bridge.py).
    CUSTOMERS/ORDERS live in the real, shared Supabase Postgres database
    (db.py) that the main app's process also queries independently -
    "shared data" between two separate processes means both connecting to
    the same external database, not sharing a Python object.

    log_action writes to the same `tickets` table tools.py's log_action
    writes to (entry_type="billing_action"), so a billing action taken
    here is visible to get_ticket_history in the main process too.

IDENTITY: customer_id IS NEVER A MODEL ARGUMENT
    Every tool below (`get_billing_history`, `calculate_refund`,
    `process_refund`, `log_action`) operates on the CURRENTLY AUTHENTICATED
    customer, derived server-side, never accepted as a plain argument the
    model supplies. This is the same design tools.py uses for its
    same-process tools (deriving customer_id from `config: RunnableConfig`,
    which LangGraph injects per-request and the model never sees) - the
    cross-process version of the same idea.

    Since this file is a separate process, reached over MCP, the identity
    has to travel a different path than an in-process `config` object:

        LangGraph's per-request config (api.py)
          -> auto-injected into mcp_bridge.py's `_call(config: RunnableConfig)`
             (StructuredTool._arun's built-in RunnableConfig injection - the
             same mechanism tools.py relies on, same-process)
          -> sent as `_meta={"user_id": ...}` on `client.call_tool(...)`
             (mcp.Client.call_tool's `meta=` kwarg - a real MCP protocol
             channel, NOT a tool argument)
          -> arrives here as `ctx.request_context.meta` on the `ctx: Context`
             parameter every tool below takes

    `ctx: Context` is excluded from the tool's generated JSON schema by the
    SDK itself (`Tool.from_function` in mcp/server/mcpserver/tools/base.py
    skips whatever parameter is annotated `Context` when building
    `parameters`) - it's structurally invisible in the tool definition the
    model is given, so there's no argument for the model to set. See
    mcp_bridge.py's own docstring for the full chain, and the one thing
    this design does NOT cover: `_meta`, like `ctx.headers`, is still
    client-supplied data with no cryptographic identity guarantee - this
    closes "the model can't pick whose data a billing tool acts on," not
    service-to-service auth on this server's own HTTP endpoint (a separate
    concern; see mcp_bridge.py).

    calculate_refund / process_refund keep order_id as a legitimate model
    argument (the customer has to say WHICH order) and verify ownership -
    derived customer_id vs. db.get_order(order_id)["customer_id"] - before
    acting on or revealing order details. Same shape as db.py's
    get_conversation ownership check, applied to orders.

RUN IT
    uv run python billing_server.py --port 8901
    (main.py / api.py launch this automatically in local dev - see
    api.py's LAUNCH_BILLING_SUBPROCESS for why that's conditional)
============================================================================
"""

import asyncio
import os
import sys
import uuid
from datetime import datetime, timedelta, timezone

from dotenv import load_dotenv

load_dotenv()

# /!\ psycopg's async mode cannot run on Windows' default ProactorEventLoop
#     - must be set before mcp.run() creates its own event loop. Same fix
#     as api.py, same reason - see db.py's callers for the full story.
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from mcp.server import MCPServer  # noqa: E402
from mcp.server.mcpserver import Context  # noqa: E402

import db  # noqa: E402

mcp = MCPServer(
    name="billing",
    version="1.0.0",
    instructions="Billing operations for the customer support system: order history, refund eligibility, refund processing.",
)


def _customer_id_from_ctx(ctx: Context) -> str:
    r"""Derives the AUTHENTICATED customer_id from the MCP request's `_meta` -
    the cross-process equivalent of tools.py's
    `config.get("configurable", {}).get("user_id", "unknown")`. See this
    file's module docstring and mcp_bridge.py's docstring for the full
    chain this value travels. Never accept a customer_id the MODEL supplied
    as a tool argument instead - that's the exact bug this fixes.
    """
    meta = ctx.request_context.meta or {}
    return meta.get("user_id", "unknown")


@mcp.tool()
def current_timestamp() -> dict:
    """Returns the current UTC timestamp. Call this when time context is needed."""
    now = datetime.now(timezone.utc)
    return {"iso": now.isoformat().replace("+00:00", "Z"), "date": now.strftime("%Y-%m-%d"), "epoch": int(now.timestamp())}


@mcp.tool()
async def log_action(action: str, details: str, ctx: Context) -> dict:
    r"""Logs a billing action for the CURRENT customer, written to the real
    shared tickets table - visible to get_ticket_history in the main app's
    process.

    customer_id is derived from ctx, never a model-supplied argument - see
    this file's module docstring for why.

    Args:
        action:  Short action name (e.g. 'refund_issued')
        details: Human-readable description of what happened
    """
    customer_id = _customer_id_from_ctx(ctx)
    entry_id = str(uuid.uuid4())
    record = {
        "entry_id": entry_id, "action": action, "details": details,
        "ts": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    await db.create_ticket_entry(entry_id, customer_id, "billing_action", record)
    return {"logged": True, "entry_id": entry_id}


# ── Billing tools ─────────────────────────────────────────────────────────────

@mcp.tool()
async def get_billing_history(ctx: Context) -> dict:
    r"""Retrieves all orders and billing history for the CURRENT customer.

    Takes no customer_id argument by design - it always operates on the
    authenticated identity, derived from ctx. See this file's module
    docstring for exactly how that identity reaches this process without
    ever becoming a tool argument the model can see or set.
    """
    customer_id = _customer_id_from_ctx(ctx)
    profile = await db.get_customer(customer_id)
    if not profile:
        return {"error": f"Customer {customer_id} not found"}
    orders = await db.get_orders_for_customer(customer_id)
    order_list = [{**o, "order_id": o["order_id"], "amount": float(o["amount"]), "date": str(o["order_date"])} for o in orders]
    total_spent = sum(o["amount"] for o in order_list)
    return {"customer_id": customer_id, "tier": profile["tier"], "orders": order_list, "total_spent": total_spent}


@mcp.tool()
async def calculate_refund(order_id: str, reason: str, ctx: Context) -> dict:
    r"""Calculates the refund amount for an order based on policy rules.

    order_id is a legitimate model argument (the customer has to say which
    order) - but this tool verifies the order actually belongs to the
    authenticated customer (derived from ctx, see this file's module
    docstring) before revealing anything about it, the same shape as
    db.py's get_conversation ownership check applied to orders.

    Args:
        order_id: Order identifier (e.g. 'ORD-1003')
        reason:   Reason for the refund request
    """
    customer_id = _customer_id_from_ctx(ctx)
    order = await db.get_order(order_id)
    if not order:
        return {"eligible": False, "error": f"Order {order_id} not found"}
    if order["customer_id"] != customer_id:
        return {"eligible": False, "error": f"Order {order_id} does not belong to this customer"}
    order_date = datetime.combine(order["order_date"], datetime.min.time()).replace(tzinfo=timezone.utc)
    days_since = (datetime.now(timezone.utc) - order_date).days
    eligible = days_since <= 30 and order["status"] in ("delivered", "pending")
    refund_pct = 1.0 if days_since <= 15 else 0.5
    refund_amount = round(float(order["amount"]) * refund_pct, 2) if eligible else 0
    return {
        "order_id": order_id, "eligible": eligible, "refund_amount": refund_amount,
        "days_since_purchase": days_since, "reason": reason,
        "policy_note": "Full refund within 15 days; 50% refund 15-30 days; no refund after 30 days",
    }


@mcp.tool()
async def process_refund(order_id: str, refund_amount: float, reason: str, ctx: Context) -> dict:
    r"""RISKY — Processes a confirmed refund. Requires human approval before execution.

    Same ownership check as calculate_refund - order_id stays a model
    argument, customer_id is derived from ctx and verified against the
    order before anything happens. This is the tool RISKY_TOOLS/
    halt_on_risky_tools already pauses for human approval - the ownership
    check runs BEFORE that pause, so a risky action a human is about to
    approve is never even offered against the wrong customer's order.

    Args:
        order_id:      Order identifier
        refund_amount: Amount to refund in USD
        reason:        Confirmed reason for the refund
    """
    # /!\ This tool's NAME is in RISKY_TOOLS (tools.py) and hitl.py's
    #     halt_on_risky_tools gates it for human approval - see that file's
    #     own docstring.
    customer_id = _customer_id_from_ctx(ctx)
    order = await db.get_order(order_id)
    if not order:
        return {"success": False, "error": f"Order {order_id} not found"}
    if order["customer_id"] != customer_id:
        return {"success": False, "error": f"Order {order_id} does not belong to this customer"}
    confirmation_id = "REF-" + str(uuid.uuid4())[:8].upper()
    return {
        "success": True, "confirmation_id": confirmation_id, "order_id": order_id,
        "refund_amount": refund_amount, "reason": reason,
        "estimated_arrival": (datetime.now(timezone.utc) + timedelta(days=5)).strftime("%Y-%m-%d"),
        "note": "Refund will appear on the original payment method within 5-7 business days",
    }


async def _amain() -> None:
    await db.open_pool()
    try:
        port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8901
        # MCP_HOST is configurable because the correct bind address differs
        # by environment: 127.0.0.1 (the default) for local dev, where this
        # server and its caller are on the same machine, vs. 0.0.0.0 inside
        # Docker, where docker-compose's "app" service reaches this one over
        # the bridge network by container name (http://billing:8901/mcp) -
        # a connection a loopback-only bind would never see. Set to 0.0.0.0
        # for the "billing" service in docker-compose.yml only.
        host = os.environ.get("MCP_HOST", "127.0.0.1")
        print(f"billing MCP server on http://{host}:{port}/mcp", file=sys.stderr)
        # MCPServer.run() is a sync wrapper (anyio.run(...) internally), not
        # an async one - calling it from inside our own asyncio.run() would
        # mean an event loop trying to start another event loop. The real
        # async entrypoint it wraps is run_streamable_http_async(), which
        # runs inside THIS process's loop, so db.py's pool (opened above)
        # and the MCP server share the same loop.
        await mcp.run_streamable_http_async(host=host, port=port, stateless_http=True)
    finally:
        await db.close_pool()


if __name__ == "__main__":
    # HTTP only - this server is always reached over Streamable HTTP: no
    # assumption about how the launching process's event loop works.
    asyncio.run(_amain())
