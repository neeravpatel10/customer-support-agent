# Customer Support Agent

A multi-agent customer support app. A customer chats, AI agents work the case, and anything risky waits for a
human support agent to approve it.

## How it works

1. A **supervisor** receives each message and calls the **triage** agent first, which classifies it and opens a ticket.
2. The supervisor then routes it to the **billing**, **technical**, **returns** or **escalation** agent.
3. Billing gets its tools from a **separate MCP server**.
4. Knowledge base search is **hybrid** (dense and BM25 in Pinecone) with a **cross-encoder rerank**.
5. A refund, a return or a handoff to a person **pauses the graph** (LangGraph `interrupt`) until a support agent
   approves or rejects it on the `/agent` dashboard.
6. The customer's chat updates live (server-sent events). Conversations can be resumed.

## Stack

| Part | Tool |
|---|---|
| Agents | LangGraph with `langgraph-supervisor` |
| Models | Claude, Gemini, or local Llama through Ollama (default) |
| Search | Pinecone hybrid index, cross-encoder rerank |
| Backend | FastAPI |
| Database and login | Supabase (Postgres and Auth) |
| Frontend | Next.js |
| Deployment | Docker, Google Cloud Run (backend), Vercel (frontend) |

## Run it locally

You need Python with [uv](https://docs.astral.sh/uv/), Node.js, a [Supabase](https://supabase.com) project,
a Pinecone key and a Google API key (for embeddings). Add an Anthropic key to use Claude.

```bash
uv sync
cp .env.example .env              # fill in the database URL, Supabase keys, API keys and both passwords
uv run python -m rag.ingest       # build the knowledge base index
uv run python setup.py            # create tables, seed sample data and customer logins
uv run python link_staff_accounts.py   # create the support agent login
uv run python run.py              # API on http://localhost:8000
```

On Windows, start the API with `run.py`, not `uvicorn` directly: the async Postgres driver needs the event loop
that `run.py` sets up.

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

The customer chat is at `http://localhost:3000` and the approval dashboard at `/agent`. The setup scripts create
sample logins; see `link_demo_accounts.py` and `link_staff_accounts.py`. Their passwords come from
`DEMO_PASSWORD` and `STAFF_PASSWORD` in `.env`.

To run the backend and billing server in Docker instead of `run.py`:

```bash
docker compose up --build
```

## Known limits

- The return and refund tools do not yet check that the order belongs to the signed-in customer, and the refund
  amount is not recalculated on the server. Human approval is the safeguard.
- The billing MCP server trusts the user ID it is sent. Keep it private.
- All customers, orders and articles are sample data.
