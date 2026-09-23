r"""
Multi-Agent Customer Support System — CLI Entry Point (MCP edition)

Run:
    uv run main.py                                      # interactive chat, local Ollama
    uv run main.py --model claude-sonnet-5 --demo      # demo with Claude (recommended)
    uv run main.py --model gemini-3.5-flash             # use Gemini (requires GOOGLE_API_KEY)

WHY EVERYTHING HERE IS ASYNC
    Billing's tools close over the MCP client connection (mcp_bridge.py's
    lifetime rule), so that connection has to stay open for the WHOLE
    interactive session, not just while build_support_system() runs. The
    cleanest way to guarantee that is to put the entire CLI inside one
    `async with Client(...) as client:` block and run everything - build,
    chat loop, demo scenarios - inside it.

    Concretely: `async def main()`, `await system.ainvoke(...)` everywhere,
    `input()` wrapped in `asyncio.to_thread` (blocking calls can't run
    directly inside an event loop), and this file launches billing_server.py
    as a subprocess before building the graph, and stops it on exit.

api.py is the HTTP version of this entry point; the agent code is the same.
"""

import argparse
import asyncio
import socket
import sys as _sys

# /!\ logger.py prints Unicode arrows (→) in every trace line. Windows consoles
#     without an explicit UTF-8 codepage default to cp1252, which cannot
#     encode that character - the whole graph crashes mid-run with
#     UnicodeEncodeError the first time an agent calls a tool. Fixed here, not
#     in logger.py - the crash is an environment/encoding issue, not a logic
#     bug in the logger. reconfigure() must run before any other stdout write
#     below.
_sys.stdout.reconfigure(encoding="utf-8")
_sys.stderr.reconfigure(encoding="utf-8")
import subprocess
import sys
import time
import uuid

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from mcp import Client

load_dotenv()

from graph import build_support_system
from hitl import check_for_interrupt, approve, reject, get_final_response

BILLING_PORT = 8901
BILLING_URL = f"http://127.0.0.1:{BILLING_PORT}/mcp"

# ── Terminal colours (no external deps) ───────────────────────────────────────
RESET  = "\033[0m"
BOLD   = "\033[1m"
VIOLET = "\033[38;5;141m"
CYAN   = "\033[36m"
YELLOW = "\033[33m"
RED    = "\033[31m"
GREEN  = "\033[32m"
GREY   = "\033[90m"


def _print_banner():
    print(f"\n{BOLD}{VIOLET}╔══════════════════════════════════════════════════╗")
    print(f"║   Multi-Agent Customer Support System            ║")
    print(f"╚══════════════════════════════════════════════════╝{RESET}")
    print(f"{GREY}5 subgraphs · billing over MCP · HITL on refunds/returns/escalation{RESET}\n")


def _print_interrupt(interrupt_data: dict):
    print(f"\n{BOLD}{YELLOW}━━━━ 🛑 HUMAN APPROVAL REQUIRED ━━━━{RESET}")
    print(f"{YELLOW}Action:{RESET} {interrupt_data.get('action', '?')}")
    print(f"{YELLOW}Args:{RESET}")
    for k, v in interrupt_data.get("args", {}).items():
        print(f"  {k}: {v}")
    print(f"{GREY}{interrupt_data.get('message', '')}{RESET}")
    print(f"{BOLD}{YELLOW}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━{RESET}")


async def _handle_interrupt(system, config: dict, interrupt_data: dict) -> dict:
    """Ask the human to approve or reject, then resume the graph.

    input() blocks - asyncio.to_thread keeps the event loop free while
    waiting on the terminal.
    """
    while True:
        answer = (await asyncio.to_thread(input, f"\n{BOLD}Approve this action? [y/n]: {RESET}")).strip().lower()
        if answer in ("y", "yes"):
            print(f"{GREEN}✅ Approved — resuming...{RESET}\n")
            return await approve(system, config)
        elif answer in ("n", "no"):
            print(f"{RED}❌ Rejected — agent will inform the customer.{RESET}\n")
            return await reject(system, config)
        else:
            print("Please enter y or n.")


async def _run_turn(system, config: dict, user_message: str) -> None:
    """Send one message, handle any HITL pause, print the final response."""
    print(f"{GREY}[sending to support system...]{RESET}")

    response = await system.ainvoke(
        {"messages": [HumanMessage(content=user_message)]},
        config=config,
    )

    interrupt_data = check_for_interrupt(response)
    while interrupt_data:
        _print_interrupt(interrupt_data)
        response = await _handle_interrupt(system, config, interrupt_data)
        interrupt_data = check_for_interrupt(response)

    final = get_final_response(response)
    print(f"\n{BOLD}{VIOLET}Agent:{RESET} {final}\n")


def _print_model_warning(model_name: str):
    if model_name.startswith("ollama/"):
        model = model_name[len("ollama/"):]
        print(f"{YELLOW}⚠  Local model ({model}) — tool calling works for simple scenarios.")
        print(f"   HITL gates (refunds/returns/escalation) require a cloud model.")
        print(f"   For demo with HITL: uv run main.py --model claude-sonnet-5 --demo{RESET}\n")


async def interactive_mode(system, customer_id: str = "C001", model_name: str = ""):
    """REPL — type messages, get responses, approve/reject HITL pauses."""
    config = {"configurable": {"thread_id": str(uuid.uuid4()), "user_id": customer_id}}

    _print_banner()
    _print_model_warning(model_name)
    print(f"{CYAN}Customer ID:{RESET} {customer_id}  "
          f"{CYAN}Thread:{RESET} {config['configurable']['thread_id'][:8]}...")
    print(f"{GREY}Type your message and press Enter. Type 'quit' or Ctrl+C to exit.{RESET}\n")

    while True:
        try:
            user_input = (await asyncio.to_thread(input, f"{BOLD}{CYAN}You: {RESET}")).strip()
        except (KeyboardInterrupt, EOFError):
            print(f"\n{GREY}Session ended.{RESET}")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print(f"{GREY}Goodbye.{RESET}")
            break

        await _run_turn(system, config, user_input)


async def demo_mode(system, model_name: str = ""):
    """Runs 5 pre-scripted scenarios to demonstrate all subgraphs and HITL gates."""
    _print_banner()
    _print_model_warning(model_name)
    print(f"{BOLD}Running demo — 5 scenarios across all subgraphs{RESET}\n")

    SCENARIOS = [
        {"label": "Scenario 1 — Technical, real hybrid RAG (no HITL)", "customer_id": "C001",
         "message": "Hi, I'm customer C001. I'm getting a VPN error code VPN-4092, what does it mean?",
         "auto_approve": None},
        {"label": "Scenario 2 — Billing refund over MCP (HITL: approve)", "customer_id": "C001",
         "message": "I'm customer C001. I accidentally bought a second annual Pro Plan (order ORD-1003). I want a full refund.",
         "auto_approve": True},
        {"label": "Scenario 3 — Billing refund over MCP (HITL: reject)", "customer_id": "C001",
         "message": "I'm customer C001. Can I get a refund for order ORD-1003?",
         "auto_approve": False},
        {"label": "Scenario 4 — Returns, plain Python tool (HITL: approve)", "customer_id": "C002",
         "message": "Hi I'm customer C002. I want to return order ORD-2001. I don't need it anymore.",
         "auto_approve": True},
        {"label": "Scenario 5 — Escalation, plain Python tool (HITL: approve)", "customer_id": "C003",
         "message": "I'm customer C003, enterprise. We've had 3 unresolved billing issues and need a senior account manager immediately.",
         "auto_approve": True},
    ]

    for i, scenario in enumerate(SCENARIOS, 1):
        print(f"\n{BOLD}{VIOLET}{'═' * 55}")
        print(f"  {scenario['label']}")
        print(f"{'═' * 55}{RESET}")
        print(f"{CYAN}Customer:{RESET} {scenario['customer_id']}")
        print(f"{CYAN}Message:{RESET}  {scenario['message']}\n")

        config = {"configurable": {"thread_id": str(uuid.uuid4()), "user_id": scenario["customer_id"]}}

        print(f"{GREY}[invoking...]{RESET}")
        response = await system.ainvoke(
            {"messages": [HumanMessage(content=scenario["message"])]},
            config=config,
        )

        interrupt_data = check_for_interrupt(response)
        while interrupt_data:
            _print_interrupt(interrupt_data)
            auto = scenario.get("auto_approve")
            if auto is True:
                print(f"{GREEN}[DEMO: auto-approving]{RESET}\n")
                response = await approve(system, config)
            elif auto is False:
                print(f"{RED}[DEMO: auto-rejecting]{RESET}\n")
                response = await reject(system, config)
            else:
                response = await _handle_interrupt(system, config, interrupt_data)
            interrupt_data = check_for_interrupt(response)

        final = get_final_response(response)
        print(f"\n{BOLD}{VIOLET}Response:{RESET}\n{final}\n")

    print(f"\n{BOLD}{GREEN}All scenarios complete.{RESET}\n")


# ── Billing server lifecycle ─────────────────────────────────────────────────

def _start_billing_server() -> subprocess.Popen:
    """Launches billing_server.py over HTTP.

    subprocess.Popen, not an asyncio subprocess - plain OS process creation
    works everywhere (including inside a notebook kernel on Windows, which
    asyncio subprocesses cannot do).
    """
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


async def main():
    parser = argparse.ArgumentParser(description="Multi-Agent Customer Support System")
    parser.add_argument("--model", default="ollama/llama3.1:8b",
                         help="Model to use. Local (no key): 'ollama/llama3.1:8b' (default). "
                              "Demo (requires key): 'claude-sonnet-5', 'gemini-3.5-flash'.")
    parser.add_argument("--customer", default="C001", help="Customer ID for interactive mode (default: C001)")
    parser.add_argument("--demo", action="store_true",
                         help="Run all 5 demo scenarios automatically. Use --model claude-sonnet-5 for best results.")
    args = parser.parse_args()

    print(f"{GREY}Starting billing MCP server...{RESET}")
    billing_proc = _start_billing_server()

    try:
        # This `async with` IS the connection lifecycle for billing's tools -
        # it stays open for the ENTIRE session below, not just while the
        # graph is built. Exit it early and every billing tool call fails,
        # because the bridged StructuredTools close over `client`.
        async with Client(BILLING_URL) as client:
            print(f"{GREY}Loading support system with model: {args.model}...{RESET}")
            try:
                system = await build_support_system(client, model_name=args.model)
            except Exception as e:
                print(f"{RED}Error building system: {e}{RESET}")
                print(f"{GREY}Check that the required API key is set in .env for model '{args.model}'.{RESET}")
                sys.exit(1)

            if args.demo:
                await demo_mode(system, model_name=args.model)
            else:
                await interactive_mode(system, customer_id=args.customer, model_name=args.model)
    finally:
        billing_proc.terminate()
        try:
            billing_proc.wait(timeout=5)
        except Exception:
            billing_proc.kill()


if __name__ == "__main__":
    asyncio.run(main())
