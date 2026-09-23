"use client";

/**
 * The support-agent approval dashboard.
 *
 * A SEPARATE identity and a SEPARATE route from the customer chat UI at
 * app/page.tsx - a customer login can never reach the data this page
 * shows (auth.py's get_current_agent 403s a customer JWT), and an agent
 * login can never open the customer chat (get_current_customer 401s a
 * staff-only JWT with no customer row). That separation is the entire
 * point of this design: a customer approving their own refund defeats
 * the approval gate, so the approver has to be a different identity,
 * reviewing on a different screen, entirely.
 *
 * Contract with the backend (api.py):
 *   POST /auth/agent-login  -> { staff_id, name }   (session cookie set)
 *   GET  /auth/agent-me     -> { staff_id, name }
 *   POST /auth/logout
 *   GET  /agent/pending-approvals      -> { pending_approvals: [...] }
 *   POST /agent/approve/{approval_id}  -> { status: "resolving" }
 *   POST /agent/reject/{approval_id}   -> { status: "resolving" }
 *
 * WHY POLLING, NOT SSE, FOR THE QUEUE ITSELF
 *     The customer side needs push (GET /notifications) because a
 *     customer has exactly one thing to wait for: the outcome of their
 *     own request. An agent dashboard's queue changes shape constantly
 *     (any customer's risky action can land in it, any other logged-in
 *     agent can resolve one first) - a short poll interval is the
 *     simpler, equally correct fit for a queue-shaped view, the same way
 *     an email inbox or a ticket queue UI typically polls or refreshes
 *     rather than holding one push connection per possible event.
 */

import Link from "next/link";
import { useEffect, useState } from "react";

type Agent = { staff_id: string; name: string };

type PendingApproval = {
  approval_id: string;
  thread_id: string;
  customer_id: string;
  action: string;
  args: Record<string, unknown>;
  message: string;
  created_at: string;
};

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
const POLL_INTERVAL_MS = 5000;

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

function CheckIcon({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 20 20" fill="none" className={className} aria-hidden="true">
      <path d="M4 10.5L8 14.5L16 6" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

function XIcon({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 20 20" fill="none" className={className} aria-hidden="true">
      <path d="M5 5L15 15M15 5L5 15" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
    </svg>
  );
}

function InboxIcon({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 24 24" fill="none" className={className} aria-hidden="true">
      <path
        d="M4 13.5V7.5a1.5 1.5 0 0 1 1.5-1.5h13A1.5 1.5 0 0 1 20 7.5v6"
        stroke="currentColor"
        strokeWidth="1.5"
        strokeLinecap="round"
      />
      <path
        d="M4 13.5h4.5l1.2 2h4.6l1.2-2H20V17a1.5 1.5 0 0 1-1.5 1.5h-13A1.5 1.5 0 0 1 4 17v-3.5Z"
        stroke="currentColor"
        strokeWidth="1.5"
        strokeLinejoin="round"
      />
    </svg>
  );
}

export default function AgentDashboard() {
  const [authStatus, setAuthStatus] = useState<"checking" | "loggedOut" | "loggedIn">("checking");
  const [agent, setAgent] = useState<Agent | null>(null);
  const [loginEmail, setLoginEmail] = useState("");
  const [loginPassword, setLoginPassword] = useState("");
  const [loginBusy, setLoginBusy] = useState(false);
  const [loginError, setLoginError] = useState<string | null>(null);

  const [approvals, setApprovals] = useState<PendingApproval[]>([]);
  const [queueStatus, setQueueStatus] = useState<"idle" | "loading" | "error">("idle");
  const [resolvingId, setResolvingId] = useState<string | null>(null);
  const [sessionEndedNotice, setSessionEndedNotice] = useState<string | null>(null);

  useEffect(() => {
    apiFetch("/auth/agent-me")
      .then(async (res) => {
        if (res.ok) {
          setAgent(await res.json());
          setAuthStatus("loggedIn");
        } else {
          setAuthStatus("loggedOut");
        }
      })
      .catch(() => setAuthStatus("loggedOut"));
  }, []);

  function loadQueue() {
    setQueueStatus((prev) => (prev === "idle" ? "loading" : prev));
    apiFetch("/agent/pending-approvals")
      .then(async (res) => {
        // 401/403 here means this session is no longer a valid agent
        // session - most commonly because the shared cookie got
        // overwritten by a customer login in another tab (both roles
        // authenticate against the same backend origin, one cookie jar
        // per origin). This
        // is an expected way for the session to end, not a transient
        // fetch failure, so it's handled here rather than falling
        // through to the generic error branch below, which would
        // otherwise retry the exact same failing request every
        // POLL_INTERVAL_MS forever.
        if (res.status === 401 || res.status === 403) {
          setSessionEndedNotice(await extractError(res));
          setAgent(null);
          setApprovals([]);
          setQueueStatus("idle");
          setAuthStatus("loggedOut");
          return null;
        }
        if (!res.ok) throw new Error(await extractError(res));
        return res.json();
      })
      .then((data: { pending_approvals: PendingApproval[] } | null) => {
        if (data === null) return; // handled above - session ended
        setApprovals(data.pending_approvals);
        setQueueStatus("idle");
      })
      .catch((err) => {
        console.error("GET /agent/pending-approvals failed:", err);
        setQueueStatus("error");
      });
  }

  // Poll while logged in - see this file's module docstring for why
  // polling, not SSE, is the right fit for a queue-shaped view.
  useEffect(() => {
    if (authStatus !== "loggedIn") return;
    queueMicrotask(loadQueue);
    const id = setInterval(loadQueue, POLL_INTERVAL_MS);
    return () => clearInterval(id);
  }, [authStatus]);

  async function handleLogin(e: React.FormEvent) {
    e.preventDefault();
    setLoginBusy(true);
    setLoginError(null);
    setSessionEndedNotice(null);
    try {
      const res = await apiFetch("/auth/agent-login", {
        method: "POST",
        body: JSON.stringify({ email: loginEmail, password: loginPassword }),
      });
      if (!res.ok) {
        setLoginError(await extractError(res));
        return;
      }
      const data: Agent = await res.json();
      setAgent(data);
      setAuthStatus("loggedIn");
      setLoginPassword("");
    } catch (err) {
      console.error("POST /auth/agent-login failed:", err);
      setLoginError("Could not reach the backend. Is it running?");
    } finally {
      setLoginBusy(false);
    }
  }

  async function handleLogout() {
    await apiFetch("/auth/logout", { method: "POST" });
    setAgent(null);
    setApprovals([]);
    setSessionEndedNotice(null);
    setAuthStatus("loggedOut");
    setLoginEmail("");
    setLoginPassword("");
  }

  async function resolve(approvalId: string, approved: boolean) {
    setResolvingId(approvalId);
    try {
      const res = await apiFetch(`/agent/${approved ? "approve" : "reject"}/${approvalId}`, { method: "POST" });
      if (!res.ok) {
        console.error(`POST /agent/${approved ? "approve" : "reject"}/${approvalId} failed:`, await extractError(res));
        return;
      }
      // Optimistically drop it from the list rather than waiting for the
      // next poll tick - _agent_resolve (api.py) runs in the background
      // and can take a few seconds (a real graph resume, possibly a
      // second tool call), so the row is genuinely gone from the queue
      // immediately even though full resolution is still in flight.
      setApprovals((prev) => prev.filter((a) => a.approval_id !== approvalId));
    } finally {
      setResolvingId(null);
    }
  }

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
            <div className="flex h-10 w-10 flex-shrink-0 items-center justify-center rounded-full bg-gradient-to-br from-slate-700 to-slate-900 text-sm font-semibold text-white shadow-sm">
              A
            </div>
            <div>
              <h1 className="text-lg font-semibold tracking-tight text-slate-900">Agent Dashboard</h1>
              <p className="text-xs text-slate-500">Support staff sign-in</p>
            </div>
          </div>

          {sessionEndedNotice && !loginError && (
            <p className="mb-4 rounded-xl border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-700">
              Your session ended ({sessionEndedNotice}) &mdash; log in again to keep reviewing the queue.
            </p>
          )}
          {loginError && (
            <p className="mb-4 rounded-xl border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">{loginError}</p>
          )}

          <form className="flex flex-col gap-3.5" onSubmit={handleLogin}>
            <label className="flex flex-col gap-1.5">
              <span className="text-xs font-medium text-slate-600">Email</span>
              <input
                type="email"
                className="rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2 text-sm text-slate-900 outline-none transition focus:border-slate-500 focus:bg-white focus:ring-2 focus:ring-slate-200"
                value={loginEmail}
                onChange={(e) => setLoginEmail(e.target.value)}
                placeholder="agent.morgan@example.com"
                required
              />
            </label>
            <label className="flex flex-col gap-1.5">
              <span className="text-xs font-medium text-slate-600">Password</span>
              <input
                type="password"
                className="rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2 text-sm text-slate-900 outline-none transition focus:border-slate-500 focus:bg-white focus:ring-2 focus:ring-slate-200"
                value={loginPassword}
                onChange={(e) => setLoginPassword(e.target.value)}
                required
              />
            </label>

            <button
              type="submit"
              className="mt-2 rounded-xl bg-gradient-to-r from-slate-800 to-slate-950 px-4 py-2.5 text-sm font-semibold text-white shadow-md shadow-slate-300 transition hover:shadow-lg active:scale-[0.99] disabled:opacity-40 disabled:shadow-none"
              disabled={loginBusy}
            >
              {loginBusy ? "Please wait..." : "Log in"}
            </button>
          </form>

          <p className="mt-5 rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-xs leading-relaxed text-slate-500">
            Demo agent: <code className="rounded bg-slate-200/70 px-1 py-0.5 font-mono text-[11px] text-slate-700">agent.morgan@example.com</code>{" "}
            (password: the <code className="rounded bg-slate-200/70 px-1 py-0.5 font-mono text-[11px] text-slate-700">STAFF_PASSWORD</code> set at setup)
          </p>
          <p className="mt-3 text-center text-[11px] text-slate-400">
            Not a support agent?{" "}
            <Link href="/" className="font-medium text-slate-600 underline underline-offset-2 hover:text-slate-900">
              Go to the customer chat
            </Link>
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="flex min-h-screen justify-center bg-slate-50 px-4 py-6 sm:py-8">
      <div className="flex w-full max-w-3xl flex-col gap-4">
        <header className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm shadow-slate-200/60">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2.5">
              <div className="flex h-9 w-9 flex-shrink-0 items-center justify-center rounded-full bg-gradient-to-br from-slate-700 to-slate-900 text-xs font-semibold text-white shadow-sm">
                {agent?.name?.[0]?.toUpperCase() ?? "A"}
              </div>
              <div>
                <h1 className="text-lg font-semibold tracking-tight text-slate-900">Agent Dashboard</h1>
                <p className="text-xs text-slate-500">{agent?.name} &middot; {agent?.staff_id}</p>
              </div>
            </div>
            <button
              type="button"
              className="text-xs font-medium text-slate-500 transition hover:text-slate-700"
              onClick={handleLogout}
            >
              Log out
            </button>
          </div>
        </header>

        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm shadow-slate-200/60">
          <div className="mb-4 flex items-center justify-between">
            <p className="text-sm font-semibold text-slate-900">
              Pending approvals{approvals.length > 0 ? ` (${approvals.length})` : ""}
            </p>
            <p className="text-[11px] text-slate-400">Refreshes every {POLL_INTERVAL_MS / 1000}s</p>
          </div>

          {queueStatus === "error" && (
            <p className="mb-3 rounded-xl border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
              Could not load the queue. Is the backend running?
            </p>
          )}

          {queueStatus === "loading" && approvals.length === 0 && (
            <p className="text-xs text-slate-400">Loading...</p>
          )}

          {queueStatus !== "loading" && approvals.length === 0 && queueStatus !== "error" && (
            <div className="flex flex-col items-center gap-2 py-16 text-center">
              <div className="flex h-11 w-11 items-center justify-center rounded-full bg-slate-100 text-slate-400">
                <InboxIcon className="h-5 w-5" />
              </div>
              <p className="text-sm text-slate-400">Nothing waiting on review.</p>
            </div>
          )}

          <ul className="space-y-3">
            {approvals.map((a) => (
              <li
                key={a.approval_id}
                className="rounded-2xl border border-amber-200 bg-amber-50/60 p-4 shadow-sm shadow-amber-100/60"
              >
                <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500">
                  <span className="rounded-full bg-slate-200 px-2 py-0.5 font-mono text-[10px] text-slate-700">
                    {a.customer_id}
                  </span>
                  <span className="rounded-full bg-amber-200 px-2 py-0.5 text-[10px] font-medium uppercase tracking-wide text-amber-800">
                    {a.action}
                  </span>
                  <span className="text-[10px] text-slate-400">{new Date(a.created_at).toLocaleString()}</span>
                </div>
                <p className="mt-2 text-sm text-slate-800">{a.message}</p>
                <pre className="mt-2 overflow-x-auto rounded-lg border border-amber-200 bg-white p-2 text-xs text-slate-700">
                  {JSON.stringify(a.args, null, 2)}
                </pre>
                <div className="mt-3 flex gap-2">
                  <button
                    type="button"
                    className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-sm font-medium text-white shadow-sm transition hover:bg-emerald-700 active:scale-[0.98] disabled:opacity-40"
                    onClick={() => resolve(a.approval_id, true)}
                    disabled={resolvingId === a.approval_id}
                  >
                    <CheckIcon className="h-3.5 w-3.5" />
                    Approve
                  </button>
                  <button
                    type="button"
                    className="inline-flex items-center gap-1.5 rounded-lg bg-red-600 px-3 py-1.5 text-sm font-medium text-white shadow-sm transition hover:bg-red-700 active:scale-[0.98] disabled:opacity-40"
                    onClick={() => resolve(a.approval_id, false)}
                    disabled={resolvingId === a.approval_id}
                  >
                    <XIcon className="h-3.5 w-3.5" />
                    Reject
                  </button>
                </div>
              </li>
            ))}
          </ul>
        </div>
      </div>
    </div>
  );
}
