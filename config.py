"""
Multi-Agent Customer Support System — App Configuration

Central place for model selection and app-level defaults.
"""

import os

# Default model for local testing — no API key needed.
# Swap to "claude-sonnet-5" for demo/production quality with HITL.
DEFAULT_MODEL = "ollama/llama3.1:8b"
BILLING_PORT = int(os.environ.get("BILLING_PORT", "8901"))

# /!\ Overridable via env, not hardcoded to localhost. Locally, api.py spawns
#     billing_server.py as a subprocess on this port
#     (LAUNCH_BILLING_SUBPROCESS=true, the default) - BILLING_URL just needs
#     to match. In Docker/Cloud Run, billing runs as its OWN deployed
#     service, reached over the network at whatever URL that deployment gets -
#     api.py never spawns it as a subprocess in that case
#     (LAUNCH_BILLING_SUBPROCESS=false), and BILLING_URL is set to the real
#     deployed URL instead.
BILLING_URL = os.environ.get("BILLING_URL", f"http://127.0.0.1:{BILLING_PORT}/mcp")
LAUNCH_BILLING_SUBPROCESS = os.environ.get("LAUNCH_BILLING_SUBPROCESS", "true").lower() == "true"

_CANDIDATE_MODELS = [
    ("claude-sonnet-5", "ANTHROPIC_API_KEY"),
    ("gemini-3.5-flash-lite", "GOOGLE_API_KEY"),
    ("ollama/llama3.1:8b", None),
]

_default_origins = "http://localhost:3000,http://127.0.0.1:3000"

def _get_llm(model_name: str):
    """Returns the right LangChain chat model based on a short model alias.

    Dispatch rules:
      ollama/<name>  → ChatOllama (local, no API key)
      gemini-*       → ChatGoogleGenerativeAI (GOOGLE_API_KEY in .env)
      claude-*       → ChatAnthropic (ANTHROPIC_API_KEY in .env)
      anything else  → ChatOpenAI (OPENAI_API_KEY in .env)

    EXAMPLE:
        llm = _get_llm("ollama/llama3.1:8b")  # local, no key — use for testing
        llm = _get_llm("claude-sonnet-5")      # requires ANTHROPIC_API_KEY — use for demo
        llm = _get_llm("gemini-2.5-flash")     # requires GOOGLE_API_KEY
    """
    if model_name.startswith("ollama/"):
        from langchain_ollama import ChatOllama
        return ChatOllama(model=model_name[len("ollama/"):])

    if model_name.startswith("gemini"):
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model_name)

    if model_name.startswith("claude"):
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=model_name)

    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=model_name)
