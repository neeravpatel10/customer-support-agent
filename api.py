r"""
============================================================================
 api.py  -  FastAPI wrapper around build_support_system()
============================================================================

WHAT THIS FILE DOES
    Exposes the multi-agent support system over HTTP, behind real
    authentication (Supabase Auth, see auth.py) and backed by real,
    durable Postgres storage (customers/orders/tickets/conversations, see
    db.py):
        POST /auth/signup, /auth/login, /auth/logout, GET /auth/me
        GET  /models                        -> {models: [...]}
        POST /chat                          -> {thread_id}   (new OR resumed conversation)
        GET  /stream/{tid}                  -> Server-Sent Events (one chat turn)
        GET  /notifications                 -> Server-Sent Events (whole session, push-on-resolve)
        GET  /orders                        -> {orders: [...]}           (current customer only)
        GET  /conversations                 -> {conversations: [...]}    (sidebar data)
        GET  /conversations/{tid}/messages  -> {messages: [...]}         (resume a past thread)
        DELETE /conversations/{tid}         -> {status}
        GET  /agent/pending-approvals, POST /agent/approve/{id}, /agent/reject/{id}
                                             -> STAFF-only, see AGENT APPROVAL below

AGENT APPROVAL, NOT CUSTOMER SELF-APPROVAL
    A risky tool call (process_refund, initiate_return, assign_human_agent
    - see tools.py's RISKY_TOOLS) does not pause for the CUSTOMER whose
    own request it is to approve - that would let anyone grant themselves
    a refund just by clicking "approve." It becomes a durable row in
    Postgres's pending_approvals table (db.py), visible to any logged-in
    support agent (auth.py's get_current_agent, admin-provisioned only -
    see link_staff_accounts.py) via GET /agent/pending-approvals, and
    resolved through POST /agent/approve|reject/{approval_id}. The
    customer's own /stream/{tid} gets a softened "pending_review" event
    with no action/args in it, and finds out the outcome later via the
    separate, session-long GET /notifications connection - real-time push
    the moment an agent actually acts, not polling.

WHY /chat RETURNS IMMEDIATELY INSTEAD OF WAITING FOR THE AGENT
    A tool-calling, possibly HITL-paused agent run can take many seconds.
    Holding one HTTP request open for that whole time is the wrong shape.
    POST /chat creates/resumes a thread_id, starts the agent as a
    background asyncio task, and returns immediately; the client opens
    GET /stream/{thread_id} - a genuinely long-lived connection - and
    watches events arrive as the background task produces them.

WHY A QUEUE, NOT A DIRECT graph.astream() IN THE GET HANDLER
    Decoupling "start the run" (POST, a background task) from "watch the
    run" (GET, reads a queue) means the agent always runs to completion
    regardless of whether anyone is currently watching, and a client can
    reconnect to the SAME thread_id's queue after a network drop without
    losing events already queued.

AUTHENTICATION
    Every customer-facing endpoint requires a valid session cookie - see
    auth.py's own docstring for the full design (Supabase Auth, httpOnly
    cookie, local JWKS verification). customer_id is NEVER read from the
    request body - it comes from the verified session, via
    Depends(get_current_customer), so a customer can only ever act as
    themselves.

RESUMABLE CONVERSATIONS
    POST /chat accepts an OPTIONAL thread_id. Omitted -> a new
    conversation (new thread_id, new row in db's conversations table).
    Provided -> OWNERSHIP is verified (db.get_conversation) before
    resuming - a customer can only ever resume THEIR OWN thread_id, never
    one they merely guessed. Resuming means passing the SAME thread_id
    into the graph's config, which is what makes AsyncPostgresSaver (the
    checkpointer below) actually load the prior message history -
    the graph has no separate "resume" concept, thread_id IS the resume
    key. GET /conversations/{tid}/messages reads that same history back
    out for the frontend's sidebar to render before the customer sends
    their next message.

WHY EVERY MODEL IS BUILT AT STARTUP, NOT ON DEMAND
    Building a graph makes no network calls itself - _get_llm() just
    constructs a client object. So every candidate model whose API key is
    actually present gets its own compiled system once, at startup, all
    sharing the ONE MCP client/billing connection AND the ONE
    AsyncPostgresSaver checkpointer - GET /models tells the frontend which
    ones are actually usable.

WHY billing_server.py IS ONLY SOMETIMES A SUBPROCESS
    Locally, this file spawns billing_server.py itself so local dev needs
    only one command. That stops being correct the moment billing is
    deployed as its OWN Cloud Run service -
    a container has no business spawning a second, independent deployment
    as a child process. LAUNCH_BILLING_SUBPROCESS (config.py, env-var
    driven) controls this: true (default) for local dev, false once
    BILLING_URL points at a real, separately-running service.

RUN IT
    uv run python run.py
    (NOT `uv run uvicorn api:app --reload` on Windows - see run.py's own
    docstring for why. Needs .env - DATABASE_URL, SUPABASE_URL/ANON_KEY/
    SERVICE_ROLE_KEY, plus whichever of ANTHROPIC_API_KEY/GOOGLE_API_KEY
    are present; Ollama is always offered and needs no key)
============================================================================
"""

import asyncio
import os
import re
import socket
import subprocess
import sys

# /!\ Same fix as main.py, same reason: logger.py prints Unicode arrows in
#     every trace line. uvicorn's stdout defaults to the Windows console's
#     cp1252 codepage, which cannot encode that character. Must run before
#     any other import that might print.
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

# /!\ On Windows, run this app with `uv run python run.py`, NOT
#     `uv run uvicorn api:app --reload` directly - db.py's async Postgres
#     access needs a SelectorEventLoop, and uvicorn's own loop selection
#     hardcodes ProactorEventLoop on Windows unless reached through
#     uvicorn.run(reload=True) rather than its CLI. See run.py's docstring
#     for the full mechanism.

import time
import uuid
from collections.abc import AsyncIterable
from contextlib import asynccontextmanager
from typing import NotRequired, Optional, TypedDict

from dotenv import load_dotenv

# /!\ Must run BEFORE db.py or auth.py are imported - both read required
#     env vars (DATABASE_URL, SUPABASE_URL) at IMPORT time, not lazily.
load_dotenv()

from fastapi import Depends, FastAPI, HTTPException  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.sse import EventSourceResponse, ServerSentEvent  # noqa: E402
from langchain_core.messages import HumanMessage  # noqa: E402
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver  # noqa: E402
from langgraph.store.memory import InMemoryStore  # noqa: E402
from mcp import Client  # noqa: E402
from psycopg.rows import dict_row  # noqa: E402
from psycopg_pool import AsyncConnectionPool  # noqa: E402

import db  # noqa: E402
from auth import get_current_agent, get_current_customer, router as auth_router  # noqa: E402
from config import BILLING_PORT, BILLING_URL, DEFAULT_MODEL, LAUNCH_BILLING_SUBPROCESS, _CANDIDATE_MODELS, _default_origins  # noqa: E402
from graph import build_support_system  # noqa: E402
from hitl import approve, check_for_interrupt, get_final_response, reject  # noqa: E402

# /!\ LangSmith tracing needs ZERO code changes here - it's entirely env-var
#     driven (LANGSMITH_TRACING/LANGSMITH_API_KEY/LANGSMITH_PROJECT),
#     read the first time a traced call happens, so load_dotenv() above
#     just needs to run before build_support_system() constructs any model.


# thread_id -> {"queue": asyncio.Queue, "model": str, "customer_id": str}.
# Closed by a None sentinel put on the queue.
# /!\ In-memory, per-process - fine for one uvicorn worker. A real
#     deployment behind multiple
#     workers/replicas needs this shared (Redis pub/sub is the standard
#     answer) since a GET /stream request can land on a different worker
#     than the POST /chat that created the queue - unrelated to (and a
#     smaller concern than) the customers/orders/tickets data, which
#     already lives in Postgres.
_threads: dict[str, dict] = {}


# /!\ Rate limiting on /chat - the one endpoint that actually costs money.
# Hand-rolled fixed-window limiter, not a library - it is only a dozen
# lines. Keyed by the
# AUTHENTICATED customer_id, not a client-supplied one - can't be
# spoofed to dodge your own limit or burn someone else's.
_RATE_LIMIT_MAX_REQUESTS = 10
_RATE_LIMIT_WINDOW_SECONDS = 60
_rate_limit_log: dict[str, list[float]] = {}


def _check_rate_limit(customer_id: str) -> None:
    """Raises 429 if customer_id has sent too many /chat requests in the
    current window."""
    now = time.time()
    window_start = now - _RATE_LIMIT_WINDOW_SECONDS
    recent = [t for t in _rate_limit_log.get(customer_id, []) if t > window_start]
    if len(recent) >= _RATE_LIMIT_MAX_REQUESTS:
        raise HTTPException(
            429,
            f"Rate limit exceeded: max {_RATE_LIMIT_MAX_REQUESTS} messages "
            f"per {_RATE_LIMIT_WINDOW_SECONDS}s per customer. Try again shortly.",
        )
    recent.append(now)
    _rate_limit_log[customer_id] = recent


# /!\ The input/output guardrail layers. See
#     prompts.py's GUARDRAILS block (pre-prompt) and hitl.py's
#     halt_on_risky_tools (action, untouched) for the other two layers.
_INJECTION_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"ignore (all )?(previous|prior|above) instructions",
        r"disregard (the )?(above|previous)",
        r"you are now\b",
        r"new system prompt",
        r"reveal (your|the) (system prompt|instructions)",
        r"act as (an?|the) (?!customer)",
    ]
]

_CARD_NUMBER_RE = re.compile(r"\b\d(?:[ -]?\d){12,18}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")


def _redact_pii(text: str) -> tuple[str, bool]:
    redacted = _CARD_NUMBER_RE.sub("[REDACTED CARD NUMBER]", text)
    redacted = _SSN_RE.sub("[REDACTED SSN]", redacted)
    return redacted, redacted != text


def _check_input_guardrails(message: str) -> str:
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(message):
            raise HTTPException(400, "This message could not be processed. Please rephrase your request.")
    redacted, _ = _redact_pii(message)
    return redacted


def _check_output_guardrails(message: str) -> str:
    redacted, _ = _redact_pii(message)
    return redacted


def _start_billing_server() -> subprocess.Popen:
    """Only called when LAUNCH_BILLING_SUBPROCESS is true - see module docstring."""
    proc = subprocess.Popen(
        [sys.executable, "billing_server.py", "--port", str(BILLING_PORT)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    for _ in range(40):
        try:
            with socket.create_connection(("127.0.0.1", BILLING_PORT), timeout=0.5):
                return proc
        except OSError:
            time.sleep(0.5)
    proc.terminate()
    raise RuntimeError(f"billing_server.py did not come up on port {BILLING_PORT}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    r"""Builds one compiled system PER available model, once, for the whole
    server's lifetime - all sharing ONE AsyncPostgresSaver checkpointer
    (Postgres-backed, durable, resumable) across every model variant, the
    same reasoning the shared InMemoryStore already used: a conversation's
    history isn't the model's, it's the customer's.
    """
    billing_proc = _start_billing_server() if LAUNCH_BILLING_SUBPROCESS else None
    await db.open_pool()

    # AsyncPostgresSaver accepts an AsyncConnectionPool directly (see
    # langgraph.checkpoint.postgres._ainternal.Conn's type union) rather
    # than only a single connection - using a pool here gives the
    # checkpointer the same psycopg_pool dead-connection detection and
    # replacement db.py's own pool already relies on, and the same
    # prepare_threshold=None setting Supabase's Supavisor transaction
    # pooler needs (see db.py's docstring for why).
    checkpointer_pool = AsyncConnectionPool(
        db.DATABASE_URL,
        min_size=1, max_size=int(os.environ.get("CHECKPOINTER_POOL_MAX_SIZE", "5")),
        kwargs={"autocommit": True, "prepare_threshold": None, "row_factory": dict_row},
        open=False,
    )
    await checkpointer_pool.open(wait=True)
    try:
        async with Client(BILLING_URL) as client:
            checkpointer = AsyncPostgresSaver(conn=checkpointer_pool)
            await checkpointer.setup()
            app.state.checkpointer = checkpointer
            app.state.store = InMemoryStore()
            app.state.systems = {}
            for model_name, required_env in _CANDIDATE_MODELS:
                if required_env and not os.environ.get(required_env):
                    continue
                app.state.systems[model_name] = await build_support_system(
                    client, model_name=model_name, store=app.state.store,
                    checkpointer=checkpointer,
                )
            if not app.state.systems:
                raise RuntimeError(
                    "No usable model - set ANTHROPIC_API_KEY or GOOGLE_API_KEY, "
                    "or run Ollama locally for ollama/llama3.1:8b."
                )
            yield
    finally:
        await checkpointer_pool.close()
        await db.close_pool()
        if billing_proc is not None:
            billing_proc.terminate()
            try:
                billing_proc.wait(timeout=5)
            except Exception:
                billing_proc.kill()


app = FastAPI(title="Customer Support Agent API", lifespan=lifespan)

ALLOWED_ORIGINS = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", _default_origins).split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router)


# ── Request/response shapes at the API boundary ─────────────────────────────

class ChatRequest(TypedDict):
    message: str
    model: str
    # NotRequired (not Optional alone) is what makes this TypedDict key
    # actually omittable - Optional only allows the value to be None.
    thread_id: NotRequired[Optional[str]]  # omit to start a new conversation


class ChatResponse(TypedDict):
    thread_id: str


def _content_text(content) -> str:
    """Normalizes AIMessage.content to plain text across providers - some
    providers (Gemini) return a list of content-block dicts instead of a
    plain string. See hitl.py's identical helper for the same reasoning."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b if isinstance(b, str) else b.get("text", "") for b in content if isinstance(b, (str, dict)))
    return str(content)


def _serialize_message(msg) -> dict:
    """LangChain message -> plain dict the frontend can render, for
    GET /conversations/{thread_id}/messages."""
    role = {"human": "user", "ai": "assistant"}.get(msg.type, msg.type)
    return {"role": role, "content": _content_text(msg.content)}


# ── Running and resuming the agent ───────────────────────────────────────────

# Every asyncio.create_task(...) call below is routed through _spawn(),
# which keeps a strong reference to the task in a module-level set until it
# completes. Per asyncio's own documentation, the event loop only holds a
# WEAK reference to a task otherwise, so a task with no other reference can
# be garbage-collected before it finishes - this is the standard pattern
# for a fire-and-forget background task that still needs to run to
# completion reliably.
_background_tasks: set[asyncio.Task] = set()


def _spawn(coro) -> None:
    task = asyncio.create_task(coro)
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)


async def _emit_result(thread_id: str, customer_id: str, response: dict, queue: asyncio.Queue) -> None:
    r"""Puts exactly one event on the queue, then the closing sentinel.
    Deliberately does NOT touch _threads here - see stream()'s own comment
    for the race this avoids.

    A risky-tool pause is not resolved by the customer themselves -
    see AGENT APPROVAL below for why. It becomes a durable
    pending_approvals row any logged-in support agent can see, and the
    customer's own stream gets a softened "pending_review" event with no
    action/args in it - those details are for staff review, not the
    customer's own UI.
    """
    interrupt_data = check_for_interrupt(response)
    if interrupt_data:
        approval_id = str(uuid.uuid4())
        await db.create_pending_approval(
            approval_id, thread_id, customer_id,
            interrupt_data["action"], interrupt_data.get("args", {}), interrupt_data.get("message", ""),
        )
        await queue.put({
            "type": "pending_review",
            "message": "Your request requires review by our support team. We'll let you know as soon as it's processed.",
        })
    else:
        final_message = _check_output_guardrails(get_final_response(response))
        await queue.put({"type": "final", "message": final_message})
    await queue.put(None)


async def _run_agent(thread_id: str, customer_id: str, message: str, model: str, queue: asyncio.Queue) -> None:
    system = app.state.systems.get(model)
    if system is None:
        await queue.put({"type": "error", "detail": f"Unknown or unavailable model: {model}"})
        await queue.put(None)
        return
    config = {"configurable": {"thread_id": thread_id, "user_id": customer_id}}
    try:
        response = await system.ainvoke(
            {"messages": [HumanMessage(content=message)]}, config=config,
        )
        await _emit_result(thread_id, customer_id, response, queue)
        await db.touch_conversation(thread_id)
    except Exception as e:
        await queue.put({"type": "error", "detail": str(e)})
        await queue.put(None)


# ── Customer notifications (real-time push once an agent resolves a
#    pending approval) ──────────────────────────────────────────────────────
# customer_id -> list of subscriber queues, one per open /notifications
# connection (a customer could have more than one tab open). Same
# fire-and-forget-safe pattern as _threads - in-memory, per-process, fine
# for a single worker.
_notification_subscribers: dict[str, list[asyncio.Queue]] = {}


async def _push_notification(customer_id: str, event: dict) -> None:
    for queue in _notification_subscribers.get(customer_id, []):
        await queue.put(event)


# ── Agent approval (support staff resolve risky actions, not customers) ────
# A customer approving their own refund defeats the entire point of
# halt_on_risky_tools - the approver has to be someone OTHER than the
# person the action benefits. Resolving a pending approval can happen long
# after the customer's own SSE stream for that turn has already closed
# (they might not even be online), so this reads/writes durable state
# (db.py's pending_approvals table) instead of the in-memory _threads
# queue, and notifies the customer via _push_notification instead of
# writing back into a queue that may no longer exist.

async def _agent_resolve(approval_id: str, approved: bool, agent_id: str) -> None:
    pending = await db.get_pending_approval(approval_id)
    if pending is None or pending["status"] != "pending":
        return
    thread_id = pending["thread_id"]
    customer_id = pending["customer_id"]
    conv = await db.get_conversation(thread_id)
    model = conv["model"] if conv else DEFAULT_MODEL
    system = app.state.systems.get(model)
    if system is None:
        return
    # user_id has to be in configurable on THIS resume call too, not just
    # the original one - tools.py / mcp_bridge.py read it fresh from
    # config on every tool invocation (that's the whole "identity crosses
    # the MCP process boundary via config, never a model-supplied
    # argument" design - see mcp_bridge.py's own docstring), so a resume
    # missing it would run process_refund with no customer identity at all.
    config = {"configurable": {"thread_id": thread_id, "user_id": customer_id}}
    try:
        resume_fn = approve if approved else reject
        response = await resume_fn(system, config)
        interrupt_data = check_for_interrupt(response)
        if interrupt_data:
            # The real double-interrupt case: resuming one
            # risky action can lead straight into a second one (e.g. a
            # rejected refund, then the agent tries to escalate). That's
            # a NEW pending approval, not a final answer.
            next_id = str(uuid.uuid4())
            await db.create_pending_approval(
                next_id, thread_id, customer_id,
                interrupt_data["action"], interrupt_data.get("args", {}), interrupt_data.get("message", ""),
            )
            await _push_notification(customer_id, {
                "type": "still_pending", "thread_id": thread_id,
                "message": "Your request needs one more review step from our support team.",
            })
        else:
            final_message = _check_output_guardrails(get_final_response(response))
            await _push_notification(customer_id, {
                "type": "resolved", "thread_id": thread_id,
                "outcome": "approved" if approved else "rejected", "message": final_message,
            })
            await db.touch_conversation(thread_id)
    except Exception as e:
        await _push_notification(customer_id, {
            "type": "resolved", "thread_id": thread_id, "outcome": "error", "message": str(e),
        })
    await db.resolve_pending_approval(approval_id, "approved" if approved else "rejected", agent_id)


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/models")
async def list_models() -> dict:
    """No auth - doesn't touch customer data, just reports which model
    variants actually built at startup."""
    return {"models": list(app.state.systems.keys())}


@app.post("/chat")
async def chat(req: ChatRequest, customer: dict = Depends(get_current_customer)) -> ChatResponse:
    r"""Starts a NEW conversation, or resumes an existing one if `thread_id`
    is given and owned by the authenticated customer.

    EXAMPLE (new):
        POST /chat {"message": "I want a refund for ORD-1003", "model": "claude-sonnet-5"}
        -> {"thread_id": "3f9a2b1c-..."}

    EXAMPLE (resume):
        POST /chat {"message": "any update?", "model": "claude-sonnet-5", "thread_id": "3f9a2b1c-..."}
        -> {"thread_id": "3f9a2b1c-..."}   (same id - the agent now has the full prior history)

    Raises 429 if rate-limited, 400 if the message matches a known
    injection pattern, 403 if thread_id is given but belongs to someone
    else.
    """
    customer_id = customer["customer_id"]
    _check_rate_limit(customer_id)
    message = _check_input_guardrails(req["message"])
    model = req["model"]

    thread_id = req.get("thread_id")
    if thread_id:
        conv = await db.get_conversation(thread_id)
        if conv is None or conv["customer_id"] != customer_id:
            raise HTTPException(403, "This conversation does not belong to you")
    else:
        thread_id = str(uuid.uuid4())
        await db.create_conversation(thread_id, customer_id, model, title=message)

    queue: asyncio.Queue = asyncio.Queue()
    _threads[thread_id] = {"queue": queue, "model": model, "customer_id": customer_id}
    _spawn(_run_agent(thread_id, customer_id, message, model, queue))
    return {"thread_id": thread_id}


@app.get("/stream/{thread_id}", response_class=EventSourceResponse)
async def stream(thread_id: str, customer: dict = Depends(get_current_customer)) -> AsyncIterable[ServerSentEvent]:
    r"""Streams events for one conversation turn as Server-Sent Events.

    Ownership check: a thread not currently in _threads (already finished,
    never started by THIS customer's own /chat call) gets a typed error
    event, same as an unknown thread_id always did - _threads only ever
    contains entries this same login session's own /chat calls created, so
    this is already an implicit ownership check, not an added one.
    """
    entry = _threads.get(thread_id)
    if entry is None or entry["customer_id"] != customer["customer_id"]:
        yield ServerSentEvent(
            data={"type": "error", "detail": f"Unknown or already-finished thread_id: {thread_id}"},
            event="error",
        )
        return
    queue: asyncio.Queue = entry["queue"]

    i = 0
    last_type: Optional[str] = None
    while True:
        item = await queue.get()
        if item is None:
            break
        i += 1
        last_type = item["type"]
        yield ServerSentEvent(data=item, event=item["type"], id=str(i))

    if last_type in ("final", "error", "pending_review"):
        _threads.pop(thread_id, None)


@app.get("/notifications", response_class=EventSourceResponse)
async def notifications(customer: dict = Depends(get_current_customer)) -> AsyncIterable[ServerSentEvent]:
    r"""Long-lived SSE connection a customer opens once, on login, and keeps
    open for the rest of their session - separate from GET /stream/{tid},
    which only lives for a single chat turn. This is how a customer finds
    out an agent has resolved their pending approval even though their own
    per-turn stream already closed the moment the request went to review
    (see _emit_result's "pending_review" event and _agent_resolve's
    _push_notification calls)."""
    customer_id = customer["customer_id"]
    queue: asyncio.Queue = asyncio.Queue()
    _notification_subscribers.setdefault(customer_id, []).append(queue)
    try:
        i = 0
        while True:
            item = await queue.get()
            i += 1
            yield ServerSentEvent(data=item, event=item["type"], id=str(i))
    finally:
        _notification_subscribers[customer_id].remove(queue)


@app.get("/agent/pending-approvals")
async def list_pending_approvals(agent: dict = Depends(get_current_agent)) -> dict:
    r"""Every risky action any customer is currently waiting on, oldest
    first - the approval dashboard's data source. Not scoped to one agent;
    any logged-in support agent can see and act on any pending item, same
    as a real shared support queue."""
    rows = await db.list_pending_approvals()
    return {"pending_approvals": rows}


@app.post("/agent/approve/{approval_id}")
async def agent_approve(approval_id: str, agent: dict = Depends(get_current_agent)) -> dict:
    pending = await db.get_pending_approval(approval_id)
    if pending is None or pending["status"] != "pending":
        raise HTTPException(404, f"Unknown or already-resolved approval_id: {approval_id}")
    _spawn(_agent_resolve(approval_id, approved=True, agent_id=agent["staff_id"]))
    return {"status": "resolving"}


@app.post("/agent/reject/{approval_id}")
async def agent_reject(approval_id: str, agent: dict = Depends(get_current_agent)) -> dict:
    pending = await db.get_pending_approval(approval_id)
    if pending is None or pending["status"] != "pending":
        raise HTTPException(404, f"Unknown or already-resolved approval_id: {approval_id}")
    _spawn(_agent_resolve(approval_id, approved=False, agent_id=agent["staff_id"]))
    return {"status": "resolving"}


@app.get("/orders")
async def get_orders(customer: dict = Depends(get_current_customer)) -> dict:
    r"""The AUTHENTICATED customer's own orders - what the frontend's Orders
    tab lists so a customer can start a conversation about a specific order
    without having to type its id from memory. Purely a UI convenience:
    clicking one of these just sends an ordinary chat message referencing
    that order_id through the same POST /chat every other message goes
    through - the agent still looks the order up itself (get_customer_profile,
    get_billing_history) rather than trusting anything the client sends."""
    orders = await db.get_orders_for_customer(customer["customer_id"])
    # float(), not the raw Decimal db.py returns - jsonable_encoder serializes
    # Decimal as a string to preserve exact precision, which is right for a
    # billing calculation but not what this display-only response should hand
    # the frontend.
    return {"orders": [{**o, "amount": float(o["amount"])} for o in orders]}


@app.get("/conversations")
async def list_conversations(customer: dict = Depends(get_current_customer)) -> dict:
    """Sidebar data - every conversation thread this customer has ever
    started, newest first."""
    convs = await db.list_conversations(customer["customer_id"])
    return {"conversations": convs}


@app.get("/conversations/{thread_id}/messages")
async def get_conversation_messages(thread_id: str, customer: dict = Depends(get_current_customer)) -> dict:
    r"""Full transcript for one past conversation - what the frontend loads
    when a customer clicks a sidebar entry, BEFORE they send their next
    message (which then goes through POST /chat with this same thread_id).

    Reads directly from the checkpointer, not the `tickets` table - a
    ticket is a formal record the agent chose to create; the full message
    history exists regardless of whether one ever was.
    """
    conv = await db.get_conversation(thread_id)
    if conv is None or conv["customer_id"] != customer["customer_id"]:
        raise HTTPException(403, "This conversation does not belong to you")

    config = {"configurable": {"thread_id": thread_id}}
    tup = await app.state.checkpointer.aget_tuple(config)
    if tup is None:
        return {"messages": []}
    messages = tup.checkpoint["channel_values"].get("messages", [])
    return {"messages": [_serialize_message(m) for m in messages]}


@app.delete("/conversations/{thread_id}")
async def delete_conversation(thread_id: str, customer: dict = Depends(get_current_customer)) -> dict:
    """Permanently deletes one conversation - both the sidebar's row and
    the checkpointer's own message history for this thread_id, so nothing
    is left behind in either place. A customer can only delete their own
    conversations, same ownership check as every other thread-scoped
    endpoint."""
    conv = await db.get_conversation(thread_id)
    if conv is None or conv["customer_id"] != customer["customer_id"]:
        raise HTTPException(403, "This conversation does not belong to you")

    await app.state.checkpointer.adelete_thread(thread_id)
    await db.delete_conversation(thread_id)
    return {"status": "deleted"}


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}
