r"""
============================================================================
 mcp_bridge.py  -  Turn MCP tools into LangChain tools
============================================================================

WHAT THIS FILE DOES
    ~25 lines that convert every tool on a connected MCP client into a
    LangChain `StructuredTool`, so LangGraph agents can use them.

WHEN YOU NEED IT
    MCP exposes list_tools / call_tool, and LangGraph wants LangChain tools.
    This is the adapter in between.

WHY WE WRITE IT INSTEAD OF INSTALLING A LIBRARY
    There IS a library for this: `langchain-mcp-adapters`, which gives you
    `MultiServerMCPClient`.

    We do not use it, for a concrete reason: its latest release (0.3.2) pins

        mcp<2.0.0

    Installing it DOWNGRADES the MCP SDK from 2.x to 1.x, which deletes
    `MCPServer`, breaks the one-object `Client`, and silently drops you back
    onto the handshake-era protocol.

    That is not a criticism of the library; it is what an ecosystem looks
    like a few months after a breaking spec change: the spec went stateless
    in July 2026 and the adapter layer hasn't caught up.

    The bridge is small enough that writing it beats waiting.

/!\ LIFETIME - THE THING THAT WILL BITE YOU
    The tools returned here CLOSE OVER `client`. They only work while that
    client is connected, i.e. inside its `async with` block. Let the block
    exit and every tool call fails.

    That means the client's lifetime must wrap the WHOLE RUN, not just graph
    construction:

        async with Client(...) as client:
            tools = await mcp_tools_to_langchain(client)
            graph = build_graph(tools)
            await graph.ainvoke(...)      # <- still inside the block

    So the graph cannot be built at import time; build it inside the block.
    This is the #1 thing to get right.

AUTHENTICATED IDENTITY ACROSS THE MCP PROCESS BOUNDARY
    api.py builds ONE MCP `Client` (and this bridge's tools) ONCE at server
    startup, shared by every customer's every request for the whole process
    lifetime (see api.py's lifespan) - so nothing about the CLIENT CONNECTION
    itself is ever per-customer. What IS per-customer is the `RunnableConfig`
    LangGraph passes into every node on every `.ainvoke()` call
    (`config={"configurable": {"thread_id": ..., "user_id": ...}}`, set from
    api.py's verified session - see tools.py's docstring for the same
    pattern used same-process).

    A Python `config` object can't cross a process boundary, but the one
    value that matters - the authenticated customer_id - can, via a real
    MCP protocol channel, verified by reading the installed SDKs directly:

    1. `config: RunnableConfig` on `_call` below is auto-injected by
       LangChain at call time - `StructuredTool._arun` (langchain_core/
       tools/structured.py) checks the coroutine's type hints for a
       parameter annotated exactly `RunnableConfig` and, if found, passes the
       live per-invocation config into it. This is the SAME mechanism
       tools.py's `config: RunnableConfig` parameters rely on - nothing MCP-
       specific about it, it works because `_call` is still a normal Python
       coroutine in THIS process.
    2. `mcp.Client.call_tool(name, arguments, meta=...)` (mcp/client/
       client.py) accepts a `meta: RequestParamsMeta` kwarg that becomes the
       wire request's `_meta` field - a genuine MCP protocol channel, NOT
       part of `arguments`/the tool's input schema. Server-side, the MCP SDK
       builds a fresh `Context` per inbound request (mcp/server/mcpserver/
       tools/base.py's `Tool.run(arguments, context, ...)`) whose
       `ctx.request_context.meta` carries that same `_meta` dict back out -
       see billing_server.py for the receiving end.

    `_meta` is structurally invisible to the model: it is never part of
    `t.input_schema` (what `args_schema` below is built from, what
    `bind_tools()` shows the LLM), so there is no tool argument the model
    could set to influence it - the same property tools.py's config-derived
    customer_id has, just carried across a wire instead of a function call.
    This is forwarded here, generically, for every MCP server this bridge
    talks to - an unrecognized `_meta`
    key is just ignored by a server with no use for it, so this adds no
    billing-specific coupling.

    Scope, stated plainly: `_meta`, like the `ctx.headers` property the
    SDK's own Context class carries a warning comment about, is still just
    client-supplied data over the wire - MCP's `_meta` has no cryptographic
    identity guarantee of its own. What this closes is specifically "the
    model can no longer choose whose data a billing tool call acts on,"
    because customer_id is no longer a tool argument at all. It does NOT
    add service-to-service authentication between this process and
    billing_server.py's HTTP endpoint - anyone who could reach that port
    directly (bypassing this bridge and api.py's verified session entirely)
    could still supply their own `_meta`. That's a separate concern (bearer
    auth on billing_server.py itself, e.g. audience-bound tokens), needing api.py to supply
    credentials when constructing `Client(BILLING_URL)` - out of scope here;
    see billing_server.py's own docstring for the full picture of what this
    design covers and what it doesn't.

USE IT
    from mcp import Client
    from mcp_bridge import mcp_tools_to_langchain

    async with Client("http://127.0.0.1:8801/mcp") as client:
        tools = await mcp_tools_to_langchain(client)
        agent = create_agent(model, tools)
============================================================================
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool


async def mcp_tools_to_langchain(client, only: list[str] | None = None) -> list[StructuredTool]:
    """Convert every tool on a connected MCP client into a LangChain tool.

    Args:
        client: A connected `mcp.Client` (use inside `async with`).
        only:   Optional allowlist of tool names. Everything else is skipped.
                Use this to keep an agent under the 5-7 tool routing limit
                when you are federating several servers.

    Returns:
        A list of `StructuredTool` ready for `create_agent(...)`,
        `llm.bind_tools(...)` or `ToolNode(...)`.

    EXAMPLE:
        tools = await mcp_tools_to_langchain(client, only=["search_docs"])
        [t.name for t in tools]   ->  ['search_docs']
    """
    tool_list = await client.list_tools()
    lc_tools: list[StructuredTool] = []

    for t in tool_list.tools:
        if only is not None and t.name not in only:
            continue

        # WHY the _name default argument: Python closures capture by
        # REFERENCE, not by value. Without `_name=t.name` pinning the value at
        # definition time, every tool built in this loop would call whatever
        # the LAST value of t.name was - so all of them would invoke the same
        # tool. This is the most common bug when generating tools in a loop.
        async def _call(_name: str = t.name, config: RunnableConfig = None, **kwargs: Any) -> Any:
            # /!\ SECURITY: forward the AUTHENTICATED caller's identity over
            # the wire via `_meta`, NOT as a tool argument - see this
            # module's own docstring ("AUTHENTICATED IDENTITY ACROSS THE MCP
            # PROCESS BOUNDARY") for the full reasoning. `config` is injected
            # by LangChain, not the model - it is not part of `kwargs` (the
            # model-supplied args validated against `t.input_schema` below),
            # so there is nothing here for a crafted prompt to override.
            user_id = (config or {}).get("configurable", {}).get("user_id")
            meta = {"user_id": user_id} if user_id else None
            result = await client.call_tool(_name, kwargs, meta=meta)

            # Prefer machine-readable output when the server provides it.
            # Gotcha: a tool annotated `-> dict` has NO
            # output schema, so structured_content is None and the JSON is
            # only available as text. Handle both.
            if result.structured_content is not None:
                return result.structured_content
            if not result.content:
                return ""
            text = result.content[0].text
            try:
                return json.loads(text)
            except (json.JSONDecodeError, TypeError):
                return text

        lc_tools.append(
            StructuredTool(
                name=t.name,
                description=(t.description or "").strip(),
                # An MCP input schema IS a JSON Schema, which is exactly what
                # StructuredTool wants. No translation needed.
                args_schema=t.input_schema,
                coroutine=_call,
            )
        )

    return lc_tools
