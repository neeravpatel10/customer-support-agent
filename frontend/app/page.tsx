"use client";

/**
 * A thin client for the customer support agent API,
 * sitting behind real auth (Supabase Auth via api.py's /auth/*) and
 * real Postgres-backed conversation/ticket history instead of a typed
 * customer_id field and in-memory state.
 *
 * This component still contains ZERO agent logic. It only ever talks to
 * the FastAPI backend (api.py) over its public contract:
 *   POST /auth/signup | /auth/login | /auth/logout
 *   GET  /auth/me
 *   GET  /models                              -> { models: string[] }
 *   POST /chat                                -> { thread_id }
 *   GET  /stream/{thread_id}                  -> Server-Sent Events (one turn)
 *   GET  /notifications                       -> Server-Sent Events (whole session)
 *   GET  /orders                              -> { orders: [...] }         (current customer only)
 *   GET  /conversations                       -> { conversations: [...] } (sidebar)
 *   GET  /conversations/{thread_id}/messages  -> { messages: [...] }      (resume)
 *   DELETE /conversations/{thread_id}
 * If this file ever needs to know how LangGraph, the supervisor, or MCP
 * work, that's a sign the backend's contract leaked - see api.py's own
 * module docstring for why the contract is deliberately this thin.
 *
 * NO APPROVE/REJECT UI HERE ON PURPOSE
 *     A risky action (refund, return, escalation) does not pause for
 *     THIS customer to approve - that would let anyone grant themselves
 *     a refund just by clicking a button. It pauses for a support AGENT,
 *     reviewed on a separate dashboard (see app/agent/page.tsx) that a
 *     customer session can never reach (auth.py's get_current_agent
 *     403s a customer JWT). What this file shows instead is a softened
 *     "pending_review" message with no action/args in it, and finds out
 *     the outcome later via the GET /notifications event below - real,
 *     server-pushed, not polled.
 *
 * /!\ THE COOKIE GOTCHA (read this before touching any fetch/EventSource
 *     call below): the backend and this frontend run on different ports
 *     even both under "localhost" - genuinely cross-origin. The session
 *     cookie auth.py sets is httpOnly, so this file can never read it
 *     directly, and it will NOT ride along on a cross-origin request
 *     unless the request explicitly opts in:
 *       - fetch()      needs `credentials: "include"` on EVERY call that
 *                       should be authenticated (every one below except
 *                       /auth/signup, /auth/login, and /models).
 *       - EventSource  needs `{ withCredentials: true }` as its SECOND
 *                       constructor argument - there is no header-based
 *                       alternative, EventSource can't send custom headers
 *                       at all, which is the whole reason this project
 *                       uses a cookie instead of a bearer token.
 *     Verified live with curl against the real running backend (cookie
 *     jar round-trip: login -> Set-Cookie -> /auth/me with that cookie ->
 *     200). One more real wrinkle, also verified live: auth.py sets the
 *     cookie with `secure=True`. Chrome (and curl) special-case
 *     `localhost` as a secure context and still send a Secure cookie over
 *     plain http://localhost. Firefox does NOT have that exception - it
 *     requires actual TLS for a Secure cookie even on localhost, so this
 *     whole login flow will silently fail (cookie never sent back) in
 *     Firefox during local dev. Not fixable from this file (the flag is
 *     set server-side in auth.py); flagging here since it's exactly the
 *     kind of thing that looks like a frontend bug but isn't. Use Chrome
 *     (or ship real HTTPS) for local testing; a real HTTPS deployment
 *     makes this moot.
 */

import { useEffect, useRef, useState } from "react";

type ChatMessage = { role: "user" | "agent" | "system"; content: string };
type PendingReview = { message: string };

type Customer = { customer_id: string; name: string; tier?: string };

type Conversation = {
  thread_id: string;
  model: string;
  title: string;
  created_at: string;
  last_message_at: string;
};

// api.py's GET /conversations/{tid}/messages serializes raw LangChain
// messages - which includes roles this UI never wants to render directly.
// /!\ Real shape, verified live against the running backend (not assumed
//     from the API contract doc alone): a resumed thread's history
//     contains `{"role": "tool", "content": "[{...raw JSON...}]"}` entries
//     (tool call results) AND `{"role": "assistant", "content": ""}`
//     entries (the AI message that only carried a tool_call, no text yet,
//     one turn before the real reply). Rendering either verbatim would
//     show raw JSON blobs or empty chat bubbles - see apiMessagesToChat().
type ApiMessage = { role: string; content: string };

type Order = {
  order_id: string;
  product: string;
  amount: number;
  status: string;
  order_date: string;
};

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

// /!\ Persisted across a browser refresh - genuinely missing before, and a
//     real UX gap: reloading the page silently threw away the entire
//     conversation, including a pending HITL approval card. Everything
//     needed to restore the UI (not the agent's own state - the
//     checkpointer already has that server-side, keyed by threadId) lives
//     in one localStorage entry. A stale/mid-approval thread_id is still
//     valid to resume against after a refresh - the backend's queue for it
//     is untouched, only the browser's own React state was ever lost.
//
// Namespaced by customer_id: identity comes from
// a real login, and two different accounts sharing one
// browser must never see each other's in-progress chat bleed through a
// shared localStorage key.
const STORAGE_PREFIX = "support-chat-state-v2:";

type PersistedState = {
  selectedModel: string;
  messages: ChatMessage[];
  threadId: string | null;
  pendingReview: PendingReview | null;
};

const MODEL_LABELS: Record<string, string> = {
  "claude-sonnet-5": "Claude Sonnet 5",
  "gemini-3.5-flash-lite": "Gemini 3.5 Flash Lite",
  "ollama/llama3.1:8b": "Llama 3.1 8B (local)",
};

function apiMessagesToChat(apiMessages: ApiMessage[]): ChatMessage[] {
  const out: ChatMessage[] = [];
  for (const m of apiMessages) {
    if (m.role === "tool") continue; // raw tool-result JSON, not chat content
    if (m.role === "assistant" && !m.content.trim()) continue; // tool-call-only turn
    const role: ChatMessage["role"] = m.role === "assistant" ? "agent" : m.role === "user" ? "user" : "system";
    out.push({ role, content: m.content });
  }
  return out;
}

/** Every authenticated call to the backend goes through this - it's the
 * one place `credentials: "include"` (the fetch half of the cookie
 * gotcha above) can never be forgotten. */
async function apiFetch(path: string, init?: RequestInit): Promise<Response> {
  return fetch(`${API_URL}${path}`, {
    ...init,
    credentials: "include",
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
  });
}

async function extractError(res: Response): Promise<string> {
  try {
    const body = await res.json();
    return body.detail ?? `${res.status} ${res.statusText}`;
  } catch {
    return `${res.status} ${res.statusText}`;
  }
}

// ── Small presentational icons (inline SVG, zero deps, zero logic) ───────
function ChevronDownIcon({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 20 20" fill="none" className={className} aria-hidden="true">
      <path d="M5 7.5L10 12.5L15 7.5" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

function ChatBubbleIcon({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 24 24" fill="none" className={className} aria-hidden="true">
      <path
        d="M4 5.5A2.5 2.5 0 0 1 6.5 3h11A2.5 2.5 0 0 1 20 5.5v8A2.5 2.5 0 0 1 17.5 16H10l-4.5 4v-4H6.5A2.5 2.5 0 0 1 4 13.5v-8Z"
        stroke="currentColor"
        strokeWidth="1.5"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function OrderIcon({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 24 24" fill="none" className={className} aria-hidden="true">
      <path
        d="M4 8.5A1.5 1.5 0 0 1 5.5 7h13A1.5 1.5 0 0 1 20 8.5v1.25a1.75 1.75 0 0 0 0 3.5V14.5A1.5 1.5 0 0 1 18.5 16h-13A1.5 1.5 0 0 1 4 14.5v-1.25a1.75 1.75 0 0 0 0-3.5V8.5Z"
        stroke="currentColor"
        strokeWidth="1.5"
        strokeLinejoin="round"
      />
      <path d="M14 7v9" stroke="currentColor" strokeWidth="1.5" strokeDasharray="2 2" />
    </svg>
  );
}

function SendIcon({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 24 24" fill="none" className={className} aria-hidden="true">
      <path
        d="M4.5 12L19.5 4.5L14.5 19.5L11 13L4.5 12Z"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinejoin="round"
        strokeLinecap="round"
      />
      <path d="M11 13L15.5 8.5" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
    </svg>
  );
}

export default function Home() {
  // ── Auth state ────────────────────────────────────────────────────────
  const [authStatus, setAuthStatus] = useState<"checking" | "loggedOut" | "loggedIn">("checking");
  const [customer, setCustomer] = useState<Customer | null>(null);
  const [authMode, setAuthMode] = useState<"login" | "signup">("login");
  const [authName, setAuthName] = useState("");
  const [authEmail, setAuthEmail] = useState("");
  const [authPassword, setAuthPassword] = useState("");
  const [authBusy, setAuthBusy] = useState(false);
  const [authError, setAuthError] = useState<string | null>(null);
  const [authNotice, setAuthNotice] = useState<string | null>(null);

  // ── Chat state ────────────────────────────────────────────────────────
  const [models, setModels] = useState<string[]>([]);
  const [modelsStatus, setModelsStatus] = useState<"loading" | "ready" | "error">("loading");
  const [selectedModel, setSelectedModel] = useState("");
  const [input, setInput] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [threadId, setThreadId] = useState<string | null>(null);
  const [pendingReview, setPendingReview] = useState<PendingReview | null>(null);
  const [busy, setBusy] = useState(false);
  const [restored, setRestored] = useState(false);

  // ── Sidebar (conversations) ──────────────────────────────────────────
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [conversationsStatus, setConversationsStatus] = useState<"idle" | "loading" | "error">("idle");

  // ── Orders panel ─────────────────────────────────────────────────────
  const [orders, setOrders] = useState<Order[]>([]);
  const [ordersStatus, setOrdersStatus] = useState<"idle" | "loading" | "error">("idle");
  const [activeTab, setActiveTab] = useState<"chat" | "orders">("chat");

  const eventSourceRef = useRef<EventSource | null>(null);
  const notificationsRef = useRef<EventSource | null>(null);
  const scrollRef = useRef<HTMLDivElement | null>(null);
  // Mirrors threadId for openNotifications()'s listeners, which are
  // attached once (on login) and would otherwise close over a stale
  // threadId from whichever render happened to be current at that time.
  const threadIdRef = useRef<string | null>(null);
  useEffect(() => {
    threadIdRef.current = threadId;
  }, [threadId]);

  // ── Check for an existing session on mount ───────────────────────────
  // Don't force a fresh login every page refresh - the cookie persists
  // (1h, matching Supabase's default access-token lifetime - see
  // auth.py's COOKIE_MAX_AGE_SECONDS). GET /auth/me is the non-throwing
  // way to check "am I logged in" without triggering a 401 anywhere else.
  useEffect(() => {
    apiFetch("/auth/me")
      .then(async (res) => {
        if (res.ok) {
          const data: Customer = await res.json();
          setCustomer(data);
          setAuthStatus("loggedIn");
        } else {
          setAuthStatus("loggedOut");
        }
      })
      .catch(() => setAuthStatus("loggedOut"));
  }, []);

  // Restore persisted UI state once we know who's logged in.
  // /!\ react-hooks/set-state-in-effect wants setState scheduled from a
  //     callback (a promise .then, an event handler, a timer), not called
  //     synchronously in an effect's own body - queueMicrotask satisfies
  //     that without changing when this actually runs (still before the
  //     next paint, still a one-time sync-from-localStorage on login, same
  //     reasoning as this file's other restore-on-mount comment above).
  useEffect(() => {
    if (authStatus !== "loggedIn" || !customer) return;
    queueMicrotask(() => {
      try {
        const raw = localStorage.getItem(STORAGE_PREFIX + customer.customer_id);
        if (raw) {
          const saved: PersistedState = JSON.parse(raw);
          setSelectedModel(saved.selectedModel);
          setMessages(saved.messages);
          setThreadId(saved.threadId);
          setPendingReview(saved.pendingReview);
        }
      } catch {
        // Corrupt or inaccessible localStorage (private browsing, etc.) -
        // fall through to empty-state defaults, never crash for a
        // per-viewer convenience feature.
      }
      setRestored(true);
    });
  }, [authStatus, customer]);

  useEffect(() => {
    if (!restored || !customer) return;
    const toSave: PersistedState = { selectedModel, messages, threadId, pendingReview };
    try {
      localStorage.setItem(STORAGE_PREFIX + customer.customer_id, JSON.stringify(toSave));
    } catch {
      // Same reasoning as above - a failed save shouldn't break the chat.
    }
  }, [restored, customer, selectedModel, messages, threadId, pendingReview]);

  function loadConversations() {
    setConversationsStatus("loading");
    apiFetch("/conversations")
      .then(async (res) => {
        if (!res.ok) throw new Error(await extractError(res));
        return res.json();
      })
      .then((data: { conversations: Conversation[] }) => {
        setConversations(data.conversations);
        setConversationsStatus("idle");
      })
      .catch((err) => {
        console.error("GET /conversations failed:", err);
        setConversationsStatus("error");
      });
  }

  function loadOrders() {
    setOrdersStatus("loading");
    apiFetch("/orders")
      .then(async (res) => {
        if (!res.ok) throw new Error(await extractError(res));
        return res.json();
      })
      .then((data: { orders: Order[] }) => {
        setOrders(data.orders);
        setOrdersStatus("idle");
      })
      .catch((err) => {
        console.error("GET /orders failed:", err);
        setOrdersStatus("error");
      });
  }

  // Load sidebar + orders as soon as we know who's logged in. Orders are
  // static seed data - loaded once here,
  // never re-fetched after a chat turn.
  // Same queueMicrotask reasoning as the restore effect above - loadX()
  // calls setXStatus("loading") synchronously as its first line.
  useEffect(() => {
    if (authStatus !== "loggedIn") return;
    queueMicrotask(() => {
      loadConversations();
      loadOrders();
    });
  }, [authStatus]);

  function resetChatUi() {
    eventSourceRef.current?.close();
    setMessages([]);
    setThreadId(null);
    setPendingReview(null);
    setBusy(false);
  }

  function startNewConversation() {
    resetChatUi();
    setActiveTab("chat");
    if (customer) {
      try {
        localStorage.removeItem(STORAGE_PREFIX + customer.customer_id);
      } catch {
        // best-effort, same as above
      }
    }
  }

  async function openConversation(conv: Conversation) {
    resetChatUi();
    setActiveTab("chat");
    setSelectedModel(conv.model);
    setThreadId(conv.thread_id);
    setBusy(true);
    try {
      const res = await apiFetch(`/conversations/${conv.thread_id}/messages`);
      if (!res.ok) throw new Error(await extractError(res));
      const data: { messages: ApiMessage[] } = await res.json();
      setMessages(apiMessagesToChat(data.messages));
    } catch (err) {
      console.error(`GET /conversations/${conv.thread_id}/messages failed:`, err);
      setMessages([{ role: "system", content: "Could not load that conversation." }]);
    } finally {
      setBusy(false);
    }
  }

  // Populate the model picker from whatever the backend actually built at
  // startup - never hardcode this list, it depends on which API keys the
  // backend's .env actually has. See api.py's GET /models. No auth needed
  // for this one endpoint (api.py's list_models() doesn't gate it), so it
  // loads independently of login state.
  //
  // /!\ A real bug the first version of this had: "loading" and "the fetch
  //     failed" were indistinguishable - both left `models` empty, and the
  //     UI showed "Loading..." forever either way. The most common real
  //     cause: NEXT_PUBLIC_API_URL in .env.local pointing at a port nothing
  //     is actually listening on - which, caught live in this exact
  //     session, is precisely what had happened (.env.local said :9500,
  //     run.py actually binds :8920). Track the fetch's status explicitly
  //     so a genuine failure shows as a failure, not a permanent spinner.
  useEffect(() => {
    fetch(`${API_URL}/models`)
      .then((res) => {
        if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
        return res.json();
      })
      .then((data: { models: string[] }) => {
        setModels(data.models);
        setSelectedModel((prev) => prev || data.models[0] || "");
        setModelsStatus("ready");
      })
      .catch((err) => {
        console.error(`GET ${API_URL}/models failed:`, err);
        setModelsStatus("error");
      });
  }, []);

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: "smooth" });
  }, [messages, pendingReview]);

  function appendMessage(msg: ChatMessage) {
    setMessages((prev) => [...prev, msg]);
  }

  /**
   * Opens ONE Server-Sent Events connection and watches for exactly one
   * terminal event: final, pending_review, or error. See api.py's
   * `stream()` docstring - the backend closes the connection after each
   * one, on purpose. A pending_review
   * is NOT reopened by this function again - there's nothing for this
   * customer to do next; the outcome arrives later on the separate
   * notifications connection (openNotifications below).
   */
  function openStream(tid: string) {
    eventSourceRef.current?.close();

    // withCredentials: true - the EventSource half of the cookie gotcha
    // (see this file's top-of-file comment). Without it, this SSE
    // connection is sent with no cookie at all, and api.py's stream()
    // 404s the ownership check before a single event is ever queued.
    const es = new EventSource(`${API_URL}/stream/${tid}`, { withCredentials: true });
    eventSourceRef.current = es;

    es.addEventListener("final", (event) => {
      const data = JSON.parse((event as MessageEvent).data);
      appendMessage({ role: "agent", content: data.message });
      setBusy(false);
      es.close();
      // A turn just finished - it always moves this thread to the top of
      // the sidebar (db.touch_conversation). Orders are static seed data,
      // not something a chat turn changes, so only the sidebar refreshes.
      loadConversations();
    });

    es.addEventListener("pending_review", (event) => {
      const data = JSON.parse((event as MessageEvent).data);
      setPendingReview({ message: data.message });
      setBusy(false);
      es.close();
    });

    // /!\ A genuine gotcha, verified live against the real backend: our
    //     backend sends a custom, named SSE event `event: error` for
    //     APPLICATION-level failures. The browser's native EventSource ALSO
    //     fires an event literally named "error" for CONNECTION-level
    //     failures. Both arrive through the same addEventListener("error",
    //     ...) callback - the reliable way to tell them apart is whether
    //     the event carries a `.data` payload (a real SSE message) or not
    //     (a native connection failure, nothing was ever sent).
    es.addEventListener("error", (event) => {
      const data = (event as MessageEvent).data;
      if (data) {
        const parsed = JSON.parse(data);
        appendMessage({ role: "system", content: parsed.detail ?? "Unknown error" });
      } else {
        appendMessage({ role: "system", content: "Connection to the agent was lost." });
      }
      setBusy(false);
      es.close();
    });
  }

  /**
   * The session-long notifications connection - opened once on login, kept
   * open for as long as the customer is logged in, separate from the
   * per-turn openStream() above. This is how a "resolved" or
   * "still_pending" event (pushed by api.py's _agent_resolve the moment a
   * support agent actually acts, not polled) reaches the UI even though
   * the turn's own stream already closed the instant it went to review.
   */
  function openNotifications() {
    const es = new EventSource(`${API_URL}/notifications`, { withCredentials: true });

    es.addEventListener("resolved", (event) => {
      const data = JSON.parse((event as MessageEvent).data);
      if (data.thread_id === threadIdRef.current) {
        setPendingReview(null);
        appendMessage({ role: "agent", content: data.message });
      }
      loadConversations();
    });

    es.addEventListener("still_pending", (event) => {
      const data = JSON.parse((event as MessageEvent).data);
      if (data.thread_id === threadIdRef.current) {
        setPendingReview({ message: data.message });
      }
    });

    return es;
  }

  // One long-lived /notifications connection for the whole logged-in
  // session - opened once here, not per-turn like openStream(). Closed on
  // logout (handleLogout below) and on unmount.
  useEffect(() => {
    if (authStatus !== "loggedIn") return;
    const es = openNotifications();
    notificationsRef.current = es;
    return () => es.close();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [authStatus]);

  /**
   * `overrideText`, when given, lets a click elsewhere in the UI (an order
   * chip - see askAboutOrder below) send a message exactly as if the
   * customer had typed and submitted it themselves, reusing this same
   * POST /chat + openStream path rather than a separate one. Omitted, this
   * behaves exactly as before: read `input`, clear it after sending.
   */
  async function sendMessage(overrideText?: string) {
    const text = (overrideText ?? input).trim();
    if (!text || busy || !selectedModel) return;

    appendMessage({ role: "user", content: text });
    if (overrideText === undefined) setInput("");
    setBusy(true);

    try {
      // thread_id is only included when we're actually resuming one -
      // api.py's ChatRequest treats an OMITTED key as "start a new
      // conversation" (see its NotRequired[...] comment); sending the key
      // with an explicit null works too since `req.get("thread_id")` is
      // falsy either way, but omitting it matches the documented contract.
      const body: Record<string, unknown> = { message: text, model: selectedModel };
      if (threadId) body.thread_id = threadId;

      const res = await apiFetch("/chat", { method: "POST", body: JSON.stringify(body) });
      if (!res.ok) {
        appendMessage({ role: "system", content: await extractError(res) });
        setBusy(false);
        return;
      }
      const data = await res.json();
      const isNewThread = data.thread_id !== threadId;
      setThreadId(data.thread_id);
      openStream(data.thread_id);
      if (isNewThread) loadConversations(); // new row was created server-side
    } catch (err) {
      console.error("POST /chat failed:", err);
      appendMessage({ role: "system", content: "Could not reach the agent. Is the backend running?" });
      setBusy(false);
    }
  }

  /**
   * Lets a customer start (or continue) a conversation by clicking an
   * order instead of typing its id - either from the Orders tab, or from
   * the quick-pick row shown in the chat's own empty state. Sends into
   * whichever thread is currently open (same as typing would), so this
   * also works as the answer to "which order is this about?" mid-chat.
   */
  function askAboutOrder(order: Order) {
    setActiveTab("chat");
    sendMessage(`I have a question about order ${order.order_id} (${order.product}).`);
  }

  // ── Auth actions ──────────────────────────────────────────────────────

  async function handleLogin(e: React.FormEvent) {
    e.preventDefault();
    setAuthBusy(true);
    setAuthError(null);
    setAuthNotice(null);
    try {
      const res = await apiFetch("/auth/login", {
        method: "POST",
        body: JSON.stringify({ email: authEmail, password: authPassword }),
      });
      if (!res.ok) {
        setAuthError(await extractError(res));
        return;
      }
      const data: Customer = await res.json();
      setCustomer(data);
      setAuthStatus("loggedIn");
      setAuthPassword("");
    } catch (err) {
      console.error("POST /auth/login failed:", err);
      setAuthError("Could not reach the backend. Is it running?");
    } finally {
      setAuthBusy(false);
    }
  }

  async function handleSignup(e: React.FormEvent) {
    e.preventDefault();
    setAuthBusy(true);
    setAuthError(null);
    setAuthNotice(null);
    try {
      const res = await apiFetch("/auth/signup", {
        method: "POST",
        body: JSON.stringify({ name: authName, email: authEmail, password: authPassword }),
      });
      // /!\ 202 = account created but the Supabase project requires email
      //     confirmation before a session exists yet (see auth.py's module
      //     docstring). This is NOT an error - show the message and drop
      //     back to the login form rather than treating it like a failure.
      if (res.status === 202) {
        const body = await res.json();
        setAuthNotice(body.detail ?? "Account created - check your email to confirm before logging in.");
        setAuthMode("login");
        return;
      }
      if (!res.ok) {
        setAuthError(await extractError(res));
        return;
      }
      const data: Customer = await res.json();
      setCustomer(data);
      setAuthStatus("loggedIn");
      setAuthPassword("");
    } catch (err) {
      console.error("POST /auth/signup failed:", err);
      setAuthError("Could not reach the backend. Is it running?");
    } finally {
      setAuthBusy(false);
    }
  }

  async function handleLogout() {
    await apiFetch("/auth/logout", { method: "POST" });
    notificationsRef.current?.close();
    resetChatUi();
    setConversations([]);
    setOrders([]);
    setRestored(false);
    setCustomer(null);
    setAuthStatus("loggedOut");
    setAuthEmail("");
    setAuthPassword("");
    setAuthName("");
  }

  const locked = messages.length > 0;

  // ── Auth screens ──────────────────────────────────────────────────────

  if (authStatus === "checking") {
    return (
      <div className="flex min-h-screen items-center justify-center bg-slate-50">
        <div className="flex flex-col items-center gap-3">
          <span className="h-8 w-8 animate-spin rounded-full border-2 border-slate-200 border-t-indigo-600" />
          <p className="text-sm text-slate-400">Checking session...</p>
        </div>
      </div>
    );
  }

  if (authStatus === "loggedOut") {
    return (
      <div className="flex min-h-screen items-center justify-center bg-slate-50 px-4 py-8">
        <div className="w-full max-w-sm rounded-2xl border border-slate-200/80 bg-white p-7 shadow-xl shadow-slate-200/60">
          <div className="mb-6 flex items-center gap-3">
            <div className="flex h-10 w-10 flex-shrink-0 items-center justify-center rounded-full bg-gradient-to-br from-indigo-500 to-violet-600 text-sm font-semibold text-white shadow-sm shadow-indigo-200">
              S
            </div>
            <div>
              <h1 className="text-lg font-semibold tracking-tight text-slate-900">Support Chat</h1>
              <p className="text-xs text-slate-500">{authMode === "login" ? "Log in to continue" : "Create an account"}</p>
            </div>
          </div>

          {authNotice && (
            <p className="mb-4 rounded-xl border border-emerald-200 bg-emerald-50 px-3 py-2 text-xs text-emerald-700">
              {authNotice}
            </p>
          )}
          {authError && (
            <p className="mb-4 rounded-xl border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">{authError}</p>
          )}

          <form className="flex flex-col gap-3.5" onSubmit={authMode === "login" ? handleLogin : handleSignup}>
            {authMode === "signup" && (
              <label className="flex flex-col gap-1.5">
                <span className="text-xs font-medium text-slate-600">Name</span>
                <input
                  className="rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2 text-sm text-slate-900 outline-none transition focus:border-indigo-500 focus:bg-white focus:ring-2 focus:ring-indigo-100"
                  value={authName}
                  onChange={(e) => setAuthName(e.target.value)}
                  required
                />
              </label>
            )}
            <label className="flex flex-col gap-1.5">
              <span className="text-xs font-medium text-slate-600">Email</span>
              <input
                type="email"
                className="rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2 text-sm text-slate-900 outline-none transition focus:border-indigo-500 focus:bg-white focus:ring-2 focus:ring-indigo-100"
                value={authEmail}
                onChange={(e) => setAuthEmail(e.target.value)}
                placeholder="alex.r@example.com"
                required
              />
            </label>
            <label className="flex flex-col gap-1.5">
              <span className="text-xs font-medium text-slate-600">Password</span>
              <input
                type="password"
                className="rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2 text-sm text-slate-900 outline-none transition focus:border-indigo-500 focus:bg-white focus:ring-2 focus:ring-indigo-100"
                value={authPassword}
                onChange={(e) => setAuthPassword(e.target.value)}
                required
              />
            </label>

            <button
              type="submit"
              className="mt-2 rounded-xl bg-gradient-to-r from-indigo-600 to-violet-600 px-4 py-2.5 text-sm font-semibold text-white shadow-md shadow-indigo-200 transition hover:shadow-lg hover:shadow-indigo-200 active:scale-[0.99] disabled:opacity-40 disabled:shadow-none"
              disabled={authBusy}
            >
              {authBusy ? "Please wait..." : authMode === "login" ? "Log in" : "Sign up"}
            </button>
          </form>

          <button
            type="button"
            className="mt-4 w-full text-center text-xs font-medium text-indigo-600 transition hover:text-indigo-800"
            onClick={() => {
              setAuthMode((m) => (m === "login" ? "signup" : "login"));
              setAuthError(null);
              setAuthNotice(null);
            }}
          >
            {authMode === "login" ? "Need an account? Sign up" : "Already have an account? Log in"}
          </button>

          {authMode === "login" && (
            <p className="mt-5 rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-xs leading-relaxed text-slate-500">
              Demo account: <code className="rounded bg-slate-200/70 px-1 py-0.5 font-mono text-[11px] text-slate-700">alex.r@example.com</code>{" "}
              (password: the <code className="rounded bg-slate-200/70 px-1 py-0.5 font-mono text-[11px] text-slate-700">DEMO_PASSWORD</code> set at setup)
            </p>
          )}
        </div>
      </div>
    );
  }

  // ── Main app (logged in) ─────────────────────────────────────────────

  return (
    <div className="flex min-h-screen justify-center bg-slate-50 px-4 py-6 sm:py-8">
      <div className="flex w-full max-w-6xl flex-col gap-4 lg:flex-row">
        {/* Sidebar */}
        <aside className="flex w-full flex-shrink-0 flex-col gap-3 lg:w-64">
          <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm shadow-slate-200/60">
            <div className="flex items-center gap-2.5">
              <div className="flex h-9 w-9 flex-shrink-0 items-center justify-center rounded-full bg-gradient-to-br from-indigo-500 to-violet-600 text-xs font-semibold text-white shadow-sm shadow-indigo-200">
                {customer?.name?.[0]?.toUpperCase() ?? "U"}
              </div>
              <div className="min-w-0">
                <p className="truncate text-sm font-semibold text-slate-900">{customer?.name}</p>
                <p className="truncate text-xs capitalize text-slate-400">{customer?.tier ?? ""} tier</p>
              </div>
            </div>
            <button
              type="button"
              className="mt-3 w-full text-left text-xs font-medium text-slate-500 transition hover:text-slate-700"
              onClick={handleLogout}
            >
              Log out
            </button>
          </div>

          <button
            type="button"
            className="rounded-xl bg-gradient-to-r from-indigo-600 to-violet-600 px-3 py-2.5 text-sm font-semibold text-white shadow-sm shadow-indigo-200 transition hover:shadow-md hover:shadow-indigo-200 active:scale-[0.99]"
            onClick={startNewConversation}
          >
            + New conversation
          </button>

          <div
            className="flex-1 overflow-y-auto rounded-2xl border border-slate-200 bg-white p-2 shadow-sm shadow-slate-200/60"
            style={{ maxHeight: "55vh" }}
          >
            <p className="px-2.5 py-1.5 text-[11px] font-semibold uppercase tracking-wide text-slate-400">Conversations</p>
            {conversationsStatus === "loading" && conversations.length === 0 && (
              <p className="px-2.5 py-1 text-xs text-slate-400">Loading...</p>
            )}
            {conversationsStatus === "error" && (
              <p className="px-2.5 py-1 text-xs text-red-500">Could not load conversations.</p>
            )}
            {conversationsStatus !== "loading" && conversations.length === 0 && conversationsStatus !== "error" && (
              <div className="flex flex-col items-center gap-2 px-3 py-8 text-center">
                <div className="flex h-9 w-9 items-center justify-center rounded-full bg-slate-100 text-slate-400">
                  <ChatBubbleIcon className="h-[18px] w-[18px]" />
                </div>
                <p className="text-xs text-slate-400">No conversations yet.</p>
              </div>
            )}
            <ul className="space-y-0.5">
              {conversations.map((c) => {
                const active = c.thread_id === threadId;
                return (
                  <li key={c.thread_id}>
                    <button
                      type="button"
                      onClick={() => openConversation(c)}
                      className={`block w-full truncate rounded-lg border-l-2 px-2.5 py-1.5 text-left text-xs transition ${
                        active
                          ? "border-indigo-600 bg-indigo-50 font-medium text-indigo-700"
                          : "border-transparent text-slate-600 hover:border-slate-200 hover:bg-slate-50"
                      }`}
                      title={c.title}
                    >
                      {c.title || "(untitled conversation)"}
                    </button>
                  </li>
                );
              })}
            </ul>
          </div>
        </aside>

        {/* Main panel */}
        <div className="flex min-w-0 flex-1 flex-col">
          <header className="mb-4 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm shadow-slate-200/60">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h1 className="text-xl font-semibold tracking-tight text-slate-900">Support Chat</h1>
                <p className="text-xs text-slate-500">A thin client for the multi-agent support API</p>
              </div>
              <div className="flex gap-1 rounded-full border border-slate-200 bg-slate-50 p-1">
                <button
                  type="button"
                  className={`rounded-full px-3.5 py-1 text-xs font-medium transition ${
                    activeTab === "chat" ? "bg-white text-indigo-700 shadow-sm" : "text-slate-500 hover:text-slate-700"
                  }`}
                  onClick={() => setActiveTab("chat")}
                >
                  Chat
                </button>
                <button
                  type="button"
                  className={`rounded-full px-3.5 py-1 text-xs font-medium transition ${
                    activeTab === "orders" ? "bg-white text-indigo-700 shadow-sm" : "text-slate-500 hover:text-slate-700"
                  }`}
                  onClick={() => {
                    setActiveTab("orders");
                    loadOrders();
                  }}
                >
                  Orders{orders.length > 0 ? ` (${orders.length})` : ""}
                </button>
              </div>
            </div>

            <div className="mt-4 flex flex-wrap gap-4">
              <label className="flex flex-1 min-w-[180px] flex-col gap-1.5">
                <span className="text-xs font-medium text-slate-600">Model</span>
                <div className="relative">
                  <select
                    className="w-full appearance-none rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2 pr-9 text-sm font-medium text-slate-900 outline-none transition focus:border-indigo-500 focus:bg-white focus:ring-2 focus:ring-indigo-100 disabled:bg-slate-100 disabled:text-slate-400"
                    value={selectedModel}
                    onChange={(e) => setSelectedModel(e.target.value)}
                    disabled={locked || modelsStatus !== "ready"}
                  >
                    {modelsStatus === "loading" && <option>Loading...</option>}
                    {modelsStatus === "error" && <option>Could not load models</option>}
                    {models.map((m) => (
                      <option key={m} value={m}>
                        {MODEL_LABELS[m] ?? m}
                      </option>
                    ))}
                  </select>
                  <ChevronDownIcon className="pointer-events-none absolute right-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
                </div>
              </label>
            </div>

            {modelsStatus === "error" && (
              <p className="mt-3 rounded-xl border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
                Could not reach <code>{API_URL}/models</code>. Is the backend running, and does{" "}
                <code>frontend/.env.local</code>&apos;s <code>NEXT_PUBLIC_API_URL</code> match the port it&apos;s
                actually on?
              </p>
            )}
          </header>

          {activeTab === "orders" ? (
            <div
              className="flex-1 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm shadow-slate-200/60"
              style={{ minHeight: "50vh" }}
            >
              <p className="mb-3 text-xs font-medium text-slate-500">
                Your orders &middot; click one to start a conversation about it
              </p>
              {ordersStatus === "loading" && orders.length === 0 && <p className="text-xs text-slate-400">Loading...</p>}
              {ordersStatus === "error" && <p className="text-xs text-red-500">Could not load orders.</p>}
              {ordersStatus !== "loading" && orders.length === 0 && ordersStatus !== "error" && (
                <div className="flex flex-col items-center gap-2 py-16 text-center">
                  <div className="flex h-11 w-11 items-center justify-center rounded-full bg-slate-100 text-slate-400">
                    <OrderIcon className="h-5 w-5" />
                  </div>
                  <p className="text-sm text-slate-400">No orders yet.</p>
                </div>
              )}
              <ul className="space-y-2.5">
                {orders.map((o) => (
                  <li key={o.order_id}>
                    <button
                      type="button"
                      onClick={() => askAboutOrder(o)}
                      disabled={busy}
                      className="w-full rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-left text-xs shadow-sm shadow-slate-200/40 transition hover:border-indigo-300 hover:bg-indigo-50/60 hover:shadow-md hover:shadow-slate-200/50 disabled:cursor-not-allowed disabled:opacity-50"
                    >
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-mono text-slate-500">{o.order_id}</span>
                        <span className="rounded-full bg-slate-200 px-2 py-0.5 text-[10px] font-medium uppercase tracking-wide text-slate-600">
                          {o.status}
                        </span>
                        <span className="text-slate-400">${Number(o.amount).toFixed(2)}</span>
                      </div>
                      <div className="mt-1.5 text-slate-700">{o.product}</div>
                      <div className="mt-1.5 text-[10px] text-slate-400">{o.order_date}</div>
                    </button>
                  </li>
                ))}
              </ul>
            </div>
          ) : (
            <>
              {/* Message list */}
              <div
                ref={scrollRef}
                className="flex-1 space-y-3.5 overflow-y-auto rounded-2xl border border-slate-200 bg-white p-5 shadow-sm shadow-slate-200/60"
                style={{ minHeight: "50vh", maxHeight: "60vh" }}
              >
                {messages.length === 0 && (
                  <div className="flex h-full flex-col items-center justify-center gap-3 py-10 text-center">
                    <div className="flex h-11 w-11 items-center justify-center rounded-full bg-indigo-50 text-indigo-400">
                      <ChatBubbleIcon className="h-5 w-5" />
                    </div>
                    <div className="space-y-1">
                      <p className="text-sm font-medium text-slate-600">Start a conversation</p>
                      <p className="text-xs text-slate-400">
                        Type a message, or pick an order below to ask about it directly.
                      </p>
                    </div>
                    {orders.length > 0 && (
                      <div className="mt-1 flex max-w-md flex-wrap items-center justify-center gap-1.5">
                        {orders.slice(0, 4).map((o) => (
                          <button
                            key={o.order_id}
                            type="button"
                            onClick={() => askAboutOrder(o)}
                            disabled={busy || !selectedModel}
                            className="rounded-full border border-indigo-200 bg-indigo-50 px-3 py-1 font-mono text-[11px] font-medium text-indigo-700 transition hover:border-indigo-400 hover:bg-indigo-100 disabled:cursor-not-allowed disabled:opacity-50"
                          >
                            {o.order_id}
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                )}

                {messages.map((m, i) => (
                  <div key={i} className={`flex items-end gap-2 ${m.role === "user" ? "justify-end" : "justify-start"}`}>
                    {m.role === "agent" && (
                      <div className="flex h-7 w-7 flex-shrink-0 items-center justify-center rounded-full bg-gradient-to-br from-slate-400 to-slate-500 text-xs font-semibold text-white shadow-sm">
                        A
                      </div>
                    )}
                    <div
                      className={
                        m.role === "user"
                          ? "max-w-[75%] rounded-2xl rounded-br-sm bg-gradient-to-br from-indigo-600 to-violet-600 px-4 py-2.5 text-sm text-white shadow-sm shadow-indigo-200"
                          : m.role === "system"
                            ? "mx-auto max-w-[90%] rounded-xl border border-red-200 bg-red-50 px-3.5 py-2.5 text-sm text-red-700"
                            : "max-w-[75%] rounded-2xl rounded-bl-sm border border-slate-200 bg-slate-50 px-4 py-2.5 text-sm text-slate-900 shadow-sm shadow-slate-200/40"
                      }
                    >
                      {m.content}
                    </div>
                    {m.role === "user" && (
                      <div className="flex h-7 w-7 flex-shrink-0 items-center justify-center rounded-full bg-indigo-100 text-xs font-semibold text-indigo-700 shadow-sm">
                        U
                      </div>
                    )}
                  </div>
                ))}

                {pendingReview && (
                  <div className="rounded-2xl border border-amber-300 bg-amber-50 p-4 shadow-sm shadow-amber-100">
                    <div className="flex items-start gap-2.5">
                      <div className="flex h-6 w-6 flex-shrink-0 items-center justify-center rounded-full bg-amber-400 text-xs font-bold text-white">
                        !
                      </div>
                      <div className="min-w-0 flex-1">
                        <p className="text-sm font-semibold text-amber-900">Under review</p>
                        <p className="mt-1 text-sm text-amber-800">{pendingReview.message}</p>
                        <p className="mt-2 flex items-center gap-1.5 text-xs text-amber-700">
                          <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-amber-500" />
                          You&apos;ll be notified here automatically once a support agent responds.
                        </p>
                      </div>
                    </div>
                  </div>
                )}

                {busy && !pendingReview && (
                  <div className="flex items-end gap-2">
                    <div className="flex h-7 w-7 flex-shrink-0 items-center justify-center rounded-full bg-gradient-to-br from-slate-400 to-slate-500 text-xs font-semibold text-white shadow-sm">
                      A
                    </div>
                    <div className="flex items-center gap-1 rounded-2xl rounded-bl-sm border border-slate-200 bg-slate-50 px-4 py-3">
                      <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-slate-400 [animation-delay:-0.3s]" />
                      <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-slate-400 [animation-delay:-0.15s]" />
                      <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-slate-400" />
                    </div>
                  </div>
                )}
              </div>

              {/* Order quick-picks - always available mid-conversation too,
                  not just in the empty state above, since this is exactly
                  what a customer needs the moment the agent asks "which
                  order?" (see BILLING_PROMPT/RETURNS_PROMPT) rather than
                  making them type an order id from memory. */}
              {messages.length > 0 && orders.length > 0 && !pendingReview && (
                <div className="mt-3 flex flex-wrap items-center gap-1.5">
                  <span className="text-[11px] font-medium text-slate-400">Ask about:</span>
                  {orders.slice(0, 5).map((o) => (
                    <button
                      key={o.order_id}
                      type="button"
                      onClick={() => askAboutOrder(o)}
                      disabled={busy}
                      className="rounded-full border border-slate-200 bg-white px-2.5 py-1 font-mono text-[11px] font-medium text-slate-600 shadow-sm transition hover:border-indigo-300 hover:bg-indigo-50 hover:text-indigo-700 disabled:cursor-not-allowed disabled:opacity-50"
                    >
                      {o.order_id}
                    </button>
                  ))}
                </div>
              )}

              {/* Input */}
              <form
                className="mt-4 flex items-center gap-2"
                onSubmit={(e) => {
                  e.preventDefault();
                  sendMessage();
                }}
              >
                <input
                  className="flex-1 rounded-full border border-slate-200 bg-white px-5 py-2.5 text-sm text-slate-900 shadow-sm shadow-slate-200/60 outline-none transition focus:border-indigo-500 focus:ring-2 focus:ring-indigo-100 disabled:bg-slate-100"
                  value={input}
                  onChange={(e) => setInput(e.target.value)}
                  placeholder="Type a message..."
                  disabled={busy || !!pendingReview}
                />
                <button
                  type="submit"
                  aria-label="Send message"
                  className="flex h-11 w-11 flex-shrink-0 items-center justify-center rounded-full bg-gradient-to-br from-indigo-600 to-violet-600 text-white shadow-sm shadow-indigo-200 transition hover:shadow-md hover:shadow-indigo-200 active:scale-[0.96] disabled:opacity-40 disabled:shadow-none"
                  disabled={busy || !!pendingReview || !input.trim() || !selectedModel}
                >
                  <SendIcon className="h-[18px] w-[18px]" />
                </button>
              </form>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
