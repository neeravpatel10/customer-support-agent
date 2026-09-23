"""
Multi-Agent Customer Support System — Trace Logger

Colour-coded stdout tracing so you can see exactly what each agent is
doing: which tools it calls, what it routes to, and when HITL fires.

Called from graph.py (tool calls + routing) and hitl.py (HITL events).
No external dependencies — plain ANSI codes only.
"""

# ── ANSI colour codes ─────────────────────────────────────────────────────────
RESET  = "\033[0m"
BOLD   = "\033[1m"
VIOLET = "\033[38;5;141m"
CYAN   = "\033[36m"
YELLOW = "\033[33m"
GREY   = "\033[90m"
GREEN  = "\033[32m"
RED    = "\033[31m"


def trace(agent: str, event: str, detail: str = "") -> None:
    """Prints a single trace line to stdout.

    Args:
        agent:  Name of the agent emitting the event (e.g. 'billing', 'triage')
        event:  One of: 'thinking', 'tool_call', 'tool_result', 'route', 'hitl', 'done'
        detail: Context string — tool name + args, route destination, etc.

    EXAMPLE output:
        [billing] thinking...
        [billing] → tool: calculate_refund(order_id='ORD-1003', reason='accidental duplicate')
        [billing] ← result: {"eligible": true, "refund_amount": 299.0, ...}
        [billing] route → hook
        [billing] ⏸  HITL — process_refund requires approval
    """
    prefix = f"{VIOLET}[{agent}]{RESET}"

    if event == "thinking":
        print(f"  {prefix} {GREY}thinking...{RESET}")

    elif event == "tool_call":
        print(f"  {prefix} {CYAN}→ tool:{RESET} {detail}")

    elif event == "tool_result":
        # Truncate long results so the terminal doesn't flood
        short = detail[:160] + "..." if len(detail) > 160 else detail
        print(f"  {prefix} {GREEN}← result:{RESET} {short}")

    elif event == "route":
        print(f"  {prefix} {GREY}route → {detail}{RESET}")

    elif event == "hitl":
        print(f"  {prefix} {BOLD}{YELLOW}⏸  HITL — {detail}{RESET}")

    elif event == "done":
        print(f"  {prefix} {GREY}done{RESET}")
