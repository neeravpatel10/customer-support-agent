"""
Multi-Agent Customer Support System — Human-in-the-Loop

Contains:
  halt_on_risky_tools — post_model_hook attached to billing, returns, escalation agents.
                        Pauses the graph via interrupt() when a RISKY tool is requested.
  check_for_interrupt — reads the interrupt payload from a graph response.
  approve / reject    — resume helpers that continue the paused graph.
  get_final_response  — extracts the last AI text message from a full_history response.

api.py exposes approve/reject as REST POST /agent/approve and /agent/reject
endpoints.

approve/reject are async (.ainvoke(), see each function's own docstring).
get_final_response filters out langgraph_supervisor's "Transferring back to
supervisor" handoff artifacts (see its own docstring) so they're never
mistaken for a real answer to the customer.
"""

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import interrupt, Command

from tools import RISKY_TOOLS
from state import SupportState
from logger import trace


def halt_on_risky_tools(state: SupportState) -> dict:
    """Post-model hook: intercepts after every LLM call in billing/returns/escalation.

    If the model wants to call a risky tool (process_refund, initiate_return,
    assign_human_agent), the graph pauses here via interrupt(). The caller must
    resume with Command(resume={"approved": True/False}).

    If approved  → returns {} so the tool call proceeds normally.
    If rejected  → injects a ToolMessage cancellation so the agent can reply.

    EXAMPLE interrupt payload seen by the reviewer:
        {"action": "process_refund", "args": {"order_id": "ORD-1003", ...},
         "message": "Agent wants to execute 'process_refund'. Review the args ..."}
    """
    last = state["messages"][-1]
    if not (isinstance(last, AIMessage) and getattr(last, "tool_calls", None)):
        return {}

    for tc in last.tool_calls:
        if tc.get("name") not in RISKY_TOOLS:
            continue

        trace("hitl", "hitl", f"{tc['name']} requires approval")

        decision = interrupt({
            "action": tc["name"],
            "args": tc.get("args", {}),
            "message": f"Agent wants to execute '{tc['name']}'. Review the args and approve or reject.",
        })

        if isinstance(decision, dict) and decision.get("approved"):
            return {}  # approved — let the tool call run

        # Rejected — inject a cancellation ToolMessage so the agent can reply to the customer
        tool_msg = ToolMessage(
            content=(
                f"Action '{tc['name']}' was rejected by the human reviewer. "
                f"Do not retry this action. Inform the customer and suggest alternatives."
            ),
            tool_call_id=tc["id"],
            name=tc["name"],
        )
        return {"messages": [tool_msg]}

    return {}


# ── Resume helpers ─────────────────────────────────────────────────────────────

def check_for_interrupt(response: dict) -> dict | None:
    """Returns the interrupt payload if the graph is paused, else None.

    EXAMPLE:
        payload = check_for_interrupt(response)
        if payload:
            print(payload["action"], payload["args"])
    """
    interrupts = response.get("__interrupt__", [])
    return interrupts[0].value if interrupts else None


async def approve(system, config: dict) -> dict:
    """Resumes a paused graph with human approval — tool call executes.

    Async because billing's subgraph contains an async tool node, so the whole
    system.ainvoke() call chain that resumes it has to be awaited from an
    async caller.
    """
    return await system.ainvoke(Command(resume={"approved": True}), config=config)


async def reject(system, config: dict) -> dict:
    """Resumes a paused graph rejecting the risky action — cancellation message injected.

    Async - see approve()'s docstring above.
    """
    return await system.ainvoke(Command(resume={"approved": False}), config=config)


def _content_text(content) -> str:
    r"""Normalizes AIMessage.content to plain text across providers.

    Different providers shape .content differently: Ollama's and
    Anthropic's is a plain string, while langchain_google_genai's is a
    LIST of content-block dicts (e.g. [{"type": "text", "text": "...",
    ...}]). Every place downstream that reads a response's text goes
    through this helper so the rest of the code can treat .content as
    plain text regardless of which provider produced it.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and "text" in block:
                parts.append(block["text"])
        return "".join(parts)
    return ""


def get_final_response(response: dict) -> str:
    r"""Extracts the last non-empty AI text message from a full_history response.

    langgraph_supervisor auto-injects an AIMessage with content
    "Transferring back to {supervisor}" every time a subgraph hands
    control back (see create_handoff_back_messages in
    langgraph_supervisor/handoff.py) and tags it with
    response_metadata["__is_handoff_back"] - skipped here so that internal
    handoff text is never mistaken for the agent's real answer to the
    customer.
    """
    messages = response.get("messages", [])
    for msg in reversed(messages):
        if not isinstance(msg, AIMessage):
            continue
        text = _content_text(msg.content).strip()
        if not text:
            continue
        if msg.response_metadata.get("__is_handoff_back"):
            continue
        return text
    return "[No response generated]"
