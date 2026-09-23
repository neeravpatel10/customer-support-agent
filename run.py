r"""
============================================================================
 run.py  -  Launcher for api.py
============================================================================

WHY THIS EXISTS
    On Windows, `uv run uvicorn api:app --reload` does not reliably give
    db.py's async Postgres access the event loop it needs. uvicorn chooses
    the event loop implementation itself (uvicorn/config.py's
    Config.get_loop_factory) rather than deferring to the ambient asyncio
    event-loop policy, and on Windows it only selects a SelectorEventLoop
    (the kind psycopg's async mode requires) when reached through
    `uvicorn.run(reload=True)` rather than through its own CLI - reload
    mode's `use_subprocess=True` path is what makes this happen.

    This file exists so `uv run python run.py` gets that correct behavior
    automatically, without needing to know uvicorn's internal loop-selection
    rules.

    This is a Windows-local-dev-only concern. Docker and Cloud Run both run
    on Linux, where this distinction doesn't apply and the production CMD is
    a plain `uvicorn api:app` with no reload - see Dockerfile's own comment.

RUN IT
    uv run python run.py          (NOT `uv run uvicorn api:app --reload` directly)
============================================================================
"""

import uvicorn

if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
