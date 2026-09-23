r"""
============================================================================
 tools.py  -  Tool definitions for the 4 plain-Python agents
============================================================================

DATA ACCESS
    Every tool that needs customers or orders calls db.py, which queries the
    shared Supabase Postgres database that both this process AND
    billing_server.py's separate process connect to independently. See
    db.py's own docstring for why.

    get_customer_profile, check_return_eligibility, initiate_return,
    create_ticket, create_tech_ticket, log_action, get_ticket_history, and
    assign_human_agent are `async def` - they do real network I/O (a Postgres
    query). graph.py's tool-execution nodes run every agent's tools
    asynchronously as a result - see that file's note on the async_tools flag.

    Ticket/action records go to the real `tickets` table
    (db.create_ticket_entry / db.get_tickets_for_customer), so they survive
    restarts and are visible to billing_server.py's process.

    search_knowledge_base (hybrid RAG), check_system_status,
    get_available_agents, schedule_pickup and current_timestamp never touch
    customers/orders or the ticket store.
============================================================================
"""

import uuid
from datetime import datetime, timezone
from typing import Optional
from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig

import db
from rag.retrieve import search as rag_search


def _utcnow_iso() -> str:
    """Returns current UTC time as an ISO-8601 string with Z suffix."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


# ── In-memory data ─────────────────────────────────────────────────────────
# Unlike CUSTOMERS/ORDERS, nothing else in this system needs to read these,
# and there's no cross-process duplication problem to solve for them.

SYSTEM_STATUS = {
    "api":       {"status": "operational", "latency_ms": 42},
    "dashboard": {"status": "operational", "latency_ms": 180},
    "vpn":       {"status": "degraded",    "latency_ms": 890, "incident": "INC-2026-0103 — investigating increased latency in EU-West region"},
    "payments":  {"status": "operational", "latency_ms": 95},
}

SUPPORT_AGENTS = [
    {"id": "AGT-001", "name": "Maria Santos", "tier": "senior",   "queue_depth": 2, "specialization": "billing"},
    {"id": "AGT-002", "name": "David Okafor", "tier": "senior",   "queue_depth": 0, "specialization": "technical"},
    {"id": "AGT-003", "name": "Lisa Park",    "tier": "standard", "queue_depth": 5, "specialization": "general"},
]


# ── Shared / Utility Tools ─────────────────────────────────────────────────────

@tool("current_timestamp")
def current_timestamp() -> dict:
    """Returns the current UTC timestamp. Call this when time context is needed."""
    now = datetime.now(timezone.utc)
    return {
        "iso":   now.isoformat().replace("+00:00", "Z"),
        "date":  now.strftime("%Y-%m-%d"),
        "epoch": int(now.timestamp()),
    }


@tool("get_ticket_history")
async def get_ticket_history(config: RunnableConfig) -> list:
    """Retrieves all past support tickets/actions for the current customer session."""
    customer_id = config.get("configurable", {}).get("user_id", "unknown")
    rows = await db.get_tickets_for_customer(customer_id)
    return [row["data"] for row in rows]


@tool("log_action")
async def log_action(action: str, details: str, config: RunnableConfig) -> dict:
    """Logs an action taken during this support session to the ticket store.

    Args:
        action:  Short action name (e.g. 'refund_issued', 'ticket_created')
        details: Human-readable description of what happened
    """
    customer_id = config.get("configurable", {}).get("user_id", "unknown")
    entry_id = str(uuid.uuid4())
    record = {
        "entry_id": entry_id,
        "action":   action,
        "details":  details,
        "ts":       _utcnow_iso(),
    }
    await db.create_ticket_entry(entry_id, customer_id, "action_log", record)
    return {"logged": True, "entry_id": entry_id}


# ── Triage Tools ───────────────────────────────────────────────────────────────

@tool("get_customer_profile")
async def get_customer_profile(config: RunnableConfig) -> dict:
    r"""Looks up the current customer's profile, tier, and order list.

    Takes no customer_id argument by design - it always operates on the
    authenticated identity, derived from config's user_id (set in api.py
    from the verified session), never on anything the model supplies. Same
    direction as every guardrail in this project: don't ask the model to
    police itself, make the wrong action structurally impossible.
    """
    customer_id = config.get("configurable", {}).get("user_id", "unknown")
    profile = await db.get_customer(customer_id)
    if not profile:
        return {"error": f"Customer {customer_id} not found"}
    orders = await db.get_orders_for_customer(customer_id)
    return {
        "customer_id": profile["customer_id"],
        "name":        profile["name"],
        "email":       profile["email"],
        "tier":        profile["tier"],
        "since":       str(profile["since"]),
        "orders":      [o["order_id"] for o in orders],
    }


@tool("create_ticket")
async def create_ticket(
    category: str,
    priority: str,
    summary: str,
    config: RunnableConfig,
) -> dict:
    """Creates a new support ticket for the current customer.

    Args:
        category:    One of 'billing', 'technical', 'returns', 'escalation', 'general'
        priority:    One of 'low', 'medium', 'high', 'urgent'
        summary:     One-sentence description of the customer's issue
    """
    customer_id = config.get("configurable", {}).get("user_id", "unknown")
    ticket_id = "TKT-" + str(uuid.uuid4())[:8].upper()
    ticket = {
        "ticket_id":  ticket_id,
        "customer_id": customer_id,
        "category":   category,
        "priority":   priority,
        "summary":    summary,
        "status":     "open",
        "created_at": _utcnow_iso(),
    }
    await db.create_ticket_entry(ticket_id, customer_id, "ticket", ticket)
    return ticket


# ── Technical Support Tools ───────────────────────────────────────────────────

@tool("search_knowledge_base")
def search_knowledge_base(query: str, category: Optional[str] = None) -> list:
    """Searches the internal knowledge base for articles matching the query.

    Args:
        query:    Search terms describing the issue
        category: Optional filter — 'billing', 'technical', 'returns', 'account', 'escalation'

    Real hybrid RAG: BM25 + dense embedding retrieval, then
    cross-encoder reranking, against a Pinecone index built by rag/ingest.py.

    EXAMPLE return value for search_knowledge_base("VPN-4092 error"):
        [{"article_id": "KB-060", "title": "Error VPN-4092: certificate expired",
          "category": "technical", "text": "...", "score": 7.91}, ...]
    """
    results = rag_search(query, category=category)
    if not results:
        return [{"id": None, "message": "No articles found. Escalate to human agent."}]
    return [
        {
            "id":       r["article_id"],
            "title":    r["title"],
            "excerpt":  r["text"][:400] + "..." if len(r["text"]) > 400 else r["text"],
            "category": r["category"],
        }
        for r in results
    ]


@tool("check_system_status")
def check_system_status(service: Optional[str] = None) -> dict:
    """Checks the current operational status of platform services.

    Args:
        service: Optional specific service — 'api', 'dashboard', 'vpn', 'payments'.
                 Omit to return status for all services.
    """
    if service:
        status = SYSTEM_STATUS.get(service.lower())
        if not status:
            return {"error": f"Unknown service: {service}. Known: {list(SYSTEM_STATUS.keys())}"}
        return {"service": service, **status}
    return {
        "overall":    "degraded" if any(s["status"] != "operational" for s in SYSTEM_STATUS.values()) else "operational",
        "services":   {name: data for name, data in SYSTEM_STATUS.items()},
        "checked_at": _utcnow_iso(),
    }


@tool("create_tech_ticket")
async def create_tech_ticket(
    title: str,
    description: str,
    severity: str,
    config: RunnableConfig,
) -> dict:
    """Creates a technical support ticket for the current customer.

    Args:
        title:        Short issue title
        description:  Detailed description of the technical problem
        severity:     One of 'low', 'medium', 'high', 'critical'
    """
    customer_id = config.get("configurable", {}).get("user_id", "unknown")
    ticket_id = "TECH-" + str(uuid.uuid4())[:8].upper()
    ticket = {
        "ticket_id":   ticket_id,
        "customer_id": customer_id,
        "type":        "technical",
        "title":       title,
        "description": description,
        "severity":    severity,
        "status":      "open",
        "assigned_to": "engineering@company.com",
        "created_at":  _utcnow_iso(),
        "sla_hours":   {"low": 72, "medium": 24, "high": 4, "critical": 1}.get(severity, 24),
    }
    await db.create_ticket_entry(ticket_id, customer_id, "tech_ticket", ticket)
    return ticket


# ── Returns Tools ──────────────────────────────────────────────────────────────

@tool("check_return_eligibility")
async def check_return_eligibility(order_id: str) -> dict:
    """Checks if an order is eligible for return based on policy rules.

    Args:
        order_id: Order identifier to check
    """
    order = await db.get_order(order_id)
    if not order:
        return {"eligible": False, "error": f"Order {order_id} not found"}
    order_date = datetime.combine(order["order_date"], datetime.min.time()).replace(tzinfo=timezone.utc)
    days_since = (datetime.now(timezone.utc) - order_date).days
    eligible = days_since <= 14 and order["status"] in ("delivered",)
    return {
        "order_id":            order_id,
        "product":             order["product"],
        "eligible":            eligible,
        "days_since_delivery": days_since,
        "return_window_days":  14,
        "reason":              "Within return window" if eligible else f"Outside 14-day return window ({days_since} days elapsed)",
    }


@tool("initiate_return")
async def initiate_return(order_id: str, reason: str, condition: str) -> dict:
    """RISKY — Initiates a return and generates a prepaid shipping label. Requires human approval.

    Args:
        order_id:  Order identifier
        reason:    Customer's reason for returning
        condition: Item condition — 'unopened', 'like_new', 'used', 'damaged'
    """
    order = await db.get_order(order_id)
    if not order:
        return {"success": False, "error": f"Order {order_id} not found"}
    rma_id   = "RMA-" + str(uuid.uuid4())[:8].upper()
    label_id = "LBL-" + str(uuid.uuid4())[:8].upper()
    return {
        "success":          True,
        "rma_id":           rma_id,
        "order_id":         order_id,
        "shipping_label_id": label_id,
        "label_url":        f"https://shipping.example.com/labels/{label_id}",
        "reason":           reason,
        "condition":        condition,
        "must_ship_by":     _utcnow_iso()[:10],
        "refund_amount":    float(order["amount"]),
        "note":             "Refund processed within 5-7 business days after item is received.",
    }


@tool("schedule_pickup")
def schedule_pickup(rma_id: str, address: str, preferred_date: str) -> dict:
    """Schedules a courier pickup for a return package.

    Args:
        rma_id:          Return merchandise authorization ID
        address:         Pickup address
        preferred_date:  Preferred pickup date (YYYY-MM-DD)
    """
    pickup_id = "PU-" + str(uuid.uuid4())[:8].upper()
    return {
        "pickup_id":      pickup_id,
        "rma_id":         rma_id,
        "address":        address,
        "scheduled_date": preferred_date,
        "time_window":    "9am - 5pm",
        "courier":        "FastShip Express",
        "tracking_url":   f"https://fastship.example.com/track/{pickup_id}",
    }


# ── Escalation Tools ───────────────────────────────────────────────────────────

@tool("get_available_agents")
def get_available_agents(specialization: Optional[str] = None) -> list:
    """Returns available human support agents, optionally filtered by specialization.

    Args:
        specialization: Optional filter — 'billing', 'technical', 'general'
    """
    agents = SUPPORT_AGENTS
    if specialization:
        agents = [a for a in agents if a["specialization"] in (specialization, "general")]
    return [
        {**a, "availability": "available" if a["queue_depth"] < 3 else "busy"}
        for a in sorted(agents, key=lambda a: a["queue_depth"])
    ]


@tool("assign_human_agent")
async def assign_human_agent(
    ticket_id: str,
    agent_id: str,
    priority: str,
    handoff_notes: str,
    config: RunnableConfig,
) -> dict:
    """RISKY — Escalates the current customer's case to a human agent. Requires human approval before handoff.

    Args:
        ticket_id:     Ticket to escalate
        agent_id:      ID of the human agent to assign (from get_available_agents)
        priority:      Escalation priority — 'normal', 'urgent'
        handoff_notes: Summary of the issue and steps already taken for the human agent
    """
    customer_id = config.get("configurable", {}).get("user_id", "unknown")
    agent = next((a for a in SUPPORT_AGENTS if a["id"] == agent_id), None)
    if not agent:
        return {"success": False, "error": f"Agent {agent_id} not found"}
    escalation_id = "ESC-" + str(uuid.uuid4())[:8].upper()
    record = {
        "escalation_id":  escalation_id,
        "customer_id":    customer_id,
        "ticket_id":      ticket_id,
        "assigned_agent": agent,
        "priority":       priority,
        "handoff_notes":  handoff_notes,
        "created_at":     _utcnow_iso(),
    }
    await db.create_ticket_entry(escalation_id, customer_id, "escalation", record)
    return {
        "success":            True,
        "escalation_id":      escalation_id,
        "assigned_to":        agent["name"],
        "agent_id":           agent_id,
        "priority":           priority,
        "estimated_response": "< 15 minutes" if priority == "urgent" else "< 2 hours",
        "confirmation":       "You will receive an email confirmation at the address on file.",
    }


# ── Toolset groupings ────────────────────────────────────────────────────────
# Billing tools live in billing_server.py, the MCP server.

SHARED_TOOLS     = [current_timestamp, get_ticket_history, log_action]
TRIAGE_TOOLS     = [get_customer_profile, create_ticket] + SHARED_TOOLS
TECHNICAL_TOOLS  = [search_knowledge_base, check_system_status, create_tech_ticket] + SHARED_TOOLS
RETURNS_TOOLS    = [get_customer_profile, check_return_eligibility, initiate_return, schedule_pickup] + SHARED_TOOLS
ESCALATION_TOOLS = [get_available_agents, assign_human_agent] + SHARED_TOOLS

# Tools that pause the graph for human review before execution.
RISKY_TOOLS = {"process_refund", "initiate_return", "assign_human_agent"}
