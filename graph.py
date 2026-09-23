r"""
============================================================================
 graph.py  -  Graph Builder
============================================================================

DESIGN NOTES
    1. _build_react_agent takes async_tools: bool = False. When True, the
       tool-execution node is an ASYNC function that calls
       raw_tool_node.ainvoke(state) instead of a sync function calling
       raw_tool_node.invoke(state).

    2. build_support_system is `async def` and takes an already-connected
       MCP client, because resolving billing's tools requires one `await`.
       The supervisor embeds 5 subgraphs as nodes.

    3. parallel_tool_calls=False when post_model_hook is set (billing,
       returns, escalation). Caught live, not theoretical - see the comment
       above llm_auto/llm_forced below for the full story.

WHY ASYNC TOOL EXECUTION IS NEEDED, VERIFIED, NOT ASSUMED
    MCP-bridged tools (mcp_bridge.py) carry a `coroutine` but no sync
    `func`. Calling one through a sync ToolNode.invoke() raises:
        NotImplementedError: StructuredTool does not support sync invocation
    This is a known, documented issue - langchain-mcp-adapters#576, not
    something obscure to this project. A minimal repro of the exact
    halt_on_risky_tools -> interrupt() -> Command(resume=...) shape, wrapped
    around an async MCP-bridged tool node and driven via .ainvoke(), behaves
    the same as the sync version: pause, payload, resume-with-approval,
    final response. Sync and async subgraphs also work nested as sibling
    nodes under the SAME create_supervisor, invoked via .ainvoke().

api.py wraps build_support_system() in FastAPI and passes in a Postgres
checkpointer.
"""

import inspect
import os
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, ToolMessage, SystemMessage
from langgraph.graph import StateGraph, MessagesState, END
from langgraph.prebuilt import ToolNode
from langgraph_supervisor import create_supervisor
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from config import _get_llm, DEFAULT_MODEL
from state import SupportState
from prompts import (
    SUPERVISOR_PROMPT, TRIAGE_PROMPT, BILLING_PROMPT,
    TECHNICAL_PROMPT, RETURNS_PROMPT, ESCALATION_PROMPT,
)
from hitl import halt_on_risky_tools
from tools import (
    TRIAGE_TOOLS, TECHNICAL_TOOLS, RETURNS_TOOLS, ESCALATION_TOOLS,
    get_ticket_history,
)
from mcp_bridge import mcp_tools_to_langchain
from logger import trace

load_dotenv()


# ── ReAct Agent Builder ────────────────────────────────────────────────────────

def _build_react_agent(
    model,
    tools: list,
    prompt: SystemMessage,
    name: str,
    state_schema=None,
    store=None,
    post_model_hook=None,
    async_tools: bool = False,
    **kwargs,
) -> object:
    r"""Builds a compiled ReAct agent subgraph.

    Args:
        model:            LangChain chat model (from _get_llm)
        tools:            List of tool-decorated functions this agent can call
        prompt:           SystemMessage prepended to every LLM call
        name:             Agent name used in trace logs and create_supervisor routing
        state_schema:     Custom state class (SupportState) or None → MessagesState
        store:            InMemoryStore for cross-thread persistence
        post_model_hook:  Function called after every LLM response (e.g. halt_on_risky_tools)
        async_tools:      /!\ Not specific to MCP: it is about whether any tool in
                          this agent's list lacks a sync entry point (billing's
                          MCP-bridged tools, and the Postgres-backed `async def`
                          tools the other agents have). Every caller below passes
                          True. Makes the tool-execution node async (.ainvoke()
                          instead of .invoke()) - required for any tool with no
                          sync entry point (MCP-bridged tools, or an `async def`
                          tool). See module docstring.

    Returns:
        Compiled StateGraph with .name set — ready to embed in the supervisor.

    EXAMPLE:
        billing = _build_react_agent(
            model=llm, tools=billing_tools,
            prompt=SystemMessage(content=BILLING_PROMPT),
            name="billing", state_schema=SupportState, store=store,
            post_model_hook=halt_on_risky_tools, async_tools=True,
        )
    """
    schema = state_schema or MessagesState

    # /!\ Real bug, caught live: when post_model_hook is set (billing/returns/
    #     escalation), the model can batch a RISKY tool call with an unrelated
    #     one in the same turn (e.g. process_refund + log_action together).
    #     halt_on_risky_tools only injects a ToolMessage for the risky call it
    #     intercepts - the other call's tool_use block is left with no
    #     tool_result, and Anthropic's API then rejects the next request
    #     ("tool_use ids were found without tool_result blocks"). This is a
    #     limitation of halt_on_risky_tools itself, not of MCP or async; it
    #     shows up whenever the model batches those two calls.
    #     Fixing it in halt_on_risky_tools would mean answering "what should
    #     happen to the OTHER tool call when the risky one is rejected?" -
    #     genuinely ambiguous. Disabling parallel tool calls for exactly the
    #     agents that have a risky-tool gate sidesteps the ambiguity
    #     structurally: one tool call per turn, so the gate always sees
    #     exactly the call it needs to judge, nothing else attached to it.
    # /!\ Second real bug, caught live driving this exact graph over the API
    #     with --model gemini-3.5-flash: parallel_tool_calls is an
    #     Anthropic-specific bind_tools() kwarg, and ChatGoogleGenerativeAI /
    #     ChatOllama reject it - "Extra inputs are not permitted" - on
    #     EVERY call, not an edge case. The fix above was tested only
    #     against Anthropic. Worse: bind_tools() itself does NOT validate
    #     eagerly for any of these providers - it happily accepts the kwarg
    #     and only fails later, inside the real API call, when the kwarg
    #     gets merged into the provider's request config. A try/except
    #     around bind_tools() itself (tried first) does NOT catch this -
    #     verified directly: `model.bind_tools(tools, parallel_tool_calls=True)`
    #     returns normally for Gemini, no exception raised at bind time.
    #
    #     The actual fix: inspect whether the kwarg is explicitly declared
    #     in bind_tools()'s own signature, not just swallowed by a generic
    #     **kwargs. ChatAnthropic.bind_tools declares
    #     `parallel_tool_calls: bool | None` by name; ChatGoogleGenerativeAI
    #     and ChatOllama's bind_tools only have `**kwargs: Any` - verified
    #     directly via inspect.signature() against both. That distinction is
    #     reliable and provider-agnostic, unlike guessing from a class name
    #     or a model-name string.
    _supports_parallel_kwarg = "parallel_tool_calls" in inspect.signature(model.bind_tools).parameters
    parallel = post_model_hook is None
    parallel_kwargs = {"parallel_tool_calls": parallel} if _supports_parallel_kwarg else {}
    llm_auto = model.bind_tools(tools, **parallel_kwargs)
    try:
        llm_forced = model.bind_tools(tools, tool_choice="any", **parallel_kwargs)
    except Exception:
        llm_forced = llm_auto

    raw_tool_node = ToolNode(tools=tools)

    def call_model(state: schema):
        trace(name, "thinking")
        messages = [prompt] + list(state["messages"])
        last = state["messages"][-1] if state["messages"] else None
        llm = llm_auto if isinstance(last, ToolMessage) else llm_forced
        response = llm.invoke(messages)

        for tc in getattr(response, "tool_calls", []):
            args_str = ", ".join(
                f"{k}={repr(v)[:50]}" for k, v in tc.get("args", {}).items()
            )
            trace(name, "tool_call", f"{tc['name']}({args_str})")

        return {"messages": [response]}

    # ── async_tools controls sync vs async tool execution ──────────────────
    # Every agent has at least one real-I/O (Postgres or MCP) async tool, so
    # every caller below passes True - see this function's own docstring.
    if async_tools:
        async def tool_node(state: schema):
            result = await raw_tool_node.ainvoke(state)
            for msg in result.get("messages", []):
                if isinstance(msg, ToolMessage):
                    trace(name, "tool_result", f"{msg.name} → {str(msg.content)[:160]}")
            return result
    else:
        def tool_node(state: schema):
            result = raw_tool_node.invoke(state)
            for msg in result.get("messages", []):
                if isinstance(msg, ToolMessage):
                    trace(name, "tool_result", f"{msg.name} → {str(msg.content)[:160]}")
            return result

    def run_hook(state: schema):
        return post_model_hook(state) if post_model_hook else {}

    def route_agent(state: schema) -> str:
        last = state["messages"][-1]
        has_calls = isinstance(last, AIMessage) and bool(getattr(last, "tool_calls", None))
        if has_calls:
            dest = "hook" if post_model_hook else "tools"
        else:
            dest = END
        trace(name, "route", dest)
        return dest

    def route_after_hook(state: schema) -> str:
        last = state["messages"][-1]
        if isinstance(last, ToolMessage):
            return "agent"
        if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
            return "tools"
        return END

    builder = StateGraph(schema)
    builder.add_node("agent", call_model)
    builder.add_node("tools", tool_node)
    builder.set_entry_point("agent")

    if post_model_hook:
        builder.add_node("hook", run_hook)
        builder.add_conditional_edges("agent", route_agent, {"hook": "hook", END: END})
        builder.add_conditional_edges(
            "hook", route_after_hook, {"tools": "tools", "agent": "agent", END: END}
        )
    else:
        builder.add_conditional_edges("agent", route_agent, {"tools": "tools", END: END})

    builder.add_edge("tools", "agent")

    compiled = builder.compile(store=store)
    compiled.name = name
    return compiled


# ── System Builder ─────────────────────────────────────────────────────────────

async def build_support_system(
    mcp_client,
    model_name: str = DEFAULT_MODEL,
    store: InMemoryStore = None,
    checkpointer: InMemorySaver = None,
) -> object:
    """Builds and returns the compiled multi-agent customer support system.

    Args:
        mcp_client:   An ALREADY-CONNECTED mcp.Client (or ClientSessionGroup)
                      pointed at billing_server.py. Caller owns the
                      connection lifetime - the `async with` must stay open
                      for the ENTIRE session, not just this call, because
                      the bridged tools close over mcp_client. See main.py.
        model_name:   Model alias for all agents. Default: local Ollama (no key).
        store:        LangGraph store passed to each subgraph (ticket records
                      themselves go to Postgres, see db.py).
        checkpointer: InMemorySaver for HITL pause/resume and conversation history.

    Returns:
        Compiled LangGraph supervisor ready to invoke via .ainvoke().

    EXAMPLE:
        async with Client("http://127.0.0.1:8901/mcp") as client:
            system = await build_support_system(client, model_name="claude-sonnet-5")
            config = {"configurable": {"thread_id": "t1", "user_id": "C001"}}
            result = await system.ainvoke({"messages": [HumanMessage("I want a refund")]}, config)
    """
    if store is None:
        store = InMemoryStore()
    if checkpointer is None:
        checkpointer = InMemorySaver()

    llm = _get_llm(model_name)

    # ── The one async step: resolve billing's tools over MCP ───────────────
    billing_tools = await mcp_tools_to_langchain(mcp_client)

    # ── Triage / Technical / Returns / Escalation ───────────────────────────
    # async_tools=True on all four - each has at least one Postgres-backed
    # async tool (see tools.py).
    triage = _build_react_agent(
        model=llm, tools=TRIAGE_TOOLS,
        prompt=SystemMessage(content=TRIAGE_PROMPT),
        name="triage", state_schema=SupportState, store=store,
        async_tools=True,
    )
    technical = _build_react_agent(
        model=llm, tools=TECHNICAL_TOOLS,
        prompt=SystemMessage(content=TECHNICAL_PROMPT),
        name="technical", state_schema=SupportState, store=store,
        async_tools=True,
    )
    returns = _build_react_agent(
        model=llm, tools=RETURNS_TOOLS,
        prompt=SystemMessage(content=RETURNS_PROMPT),
        name="returns", state_schema=SupportState, store=store,
        post_model_hook=halt_on_risky_tools,
        async_tools=True,
    )
    escalation = _build_react_agent(
        model=llm, tools=ESCALATION_TOOLS,
        prompt=SystemMessage(content=ESCALATION_PROMPT),
        name="escalation", state_schema=SupportState, store=store,
        post_model_hook=halt_on_risky_tools,
        async_tools=True,
    )

    # ── Billing - the one MCP-backed subgraph ───────────────────────────────
    billing = _build_react_agent(
        model=llm, tools=billing_tools,
        prompt=SystemMessage(content=BILLING_PROMPT),
        name="billing", state_schema=SupportState, store=store,
        post_model_hook=halt_on_risky_tools,
        async_tools=True,
    )

    # ── Parent supervisor ───────────────────────────────────────────────────
    supervisor = create_supervisor(
        agents=[triage, billing, technical, returns, escalation],
        tools=[get_ticket_history],
        model=llm,
        prompt=SystemMessage(content=SUPERVISOR_PROMPT),
        version="v2",
        output_mode="full_history",
        state_schema=SupportState,
        store=store,
    ).compile(checkpointer=checkpointer)

    return supervisor
