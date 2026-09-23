r"""
============================================================================
 auth.py  -  Authentication via Supabase Auth
============================================================================

THE FLOW
    Sign up / log in both go through THIS backend, not directly from the
    browser to Supabase - the frontend never sees a Supabase key or a raw
    JWT. This backend calls Supabase Auth's REST API server-side (using the
    project's anon key, same key that would be safe in a browser anyway,
    just kept server-side here for one reason: see COOKIES below), gets
    back an access token, and sets it as an httpOnly cookie on ITS OWN
    domain. Every subsequent request - including the EventSource stream,
    which cannot send a custom Authorization header - carries that cookie
    automatically.

WHY A COOKIE, NOT A BEARER TOKEN IN localStorage
    The browser's native EventSource API (used here for streaming)
    cannot attach a custom Authorization header - there is no way to pass
    one. A cookie set with httponly=True rides along automatically on
    EVERY request to this origin, EventSource included, and JavaScript can
    never read it (so a XSS bug can't steal the session token the way it
    could from localStorage). The real complexity this trades in: once
    frontend and backend are on genuinely different domains (Vercel +
    Cloud Run), the cookie needs SameSite=None; Secure to still ride along
    cross-site.

JWT VERIFICATION: LOCAL, VIA JWKS, NOT A SUPABASE API CALL PER REQUEST
    Supabase Auth signs tokens with an asymmetric key (ES256) and publishes
    the PUBLIC half at /auth/v1/.well-known/jwks.json - confirmed live
    against this project's own URL before writing this file, not assumed:
        curl https://<project>.supabase.co/auth/v1/.well-known/jwks.json
        -> {"keys": [{"alg": "ES256", "kty": "EC", "kid": "...", ...}]}
    PyJWT's PyJWKClient fetches and caches these keys, matches the
    incoming token's `kid` to the right one, and verifies the signature
    entirely LOCALLY - no network round-trip to Supabase on every
    authenticated request, and no shared secret this backend has to keep
    safe (only Supabase's own Auth service can ever SIGN a token; anyone
    can safely have the public key used to verify one).

WHAT get_current_customer ACTUALLY PROVES
    A verified JWT proves "Supabase Auth issued this token to auth user
    <sub>" - it says nothing about customer_id, tier, or orders, none of
    which Supabase Auth knows about. get_customer_by_auth_id (db.py) is
    the join between "who Supabase says this is" and "which row in OUR
    customers table that corresponds to" - every protected endpoint depends
    on both halves, not just a valid JWT.

SIGNUP AND EMAIL CONFIRMATION
    Supabase projects default to requiring email confirmation before a
    session is issued - a real signup would get back a user with no
    access_token yet, only a "check your email" state. For a
    demo, either disable "Confirm email" under Authentication -> Sign In /
    Providers -> Email in the Supabase dashboard (signup returns a session
    immediately, fine for a demo, NOT what a real consumer product should
    do), or leave it on and handle the pending-confirmation response
    explicitly (see the 202 branch in signup() below) - this file supports
    both, but the live demo is far smoother with confirmation disabled.
============================================================================
"""

import os

import httpx
import jwt
from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, EmailStr

import db

SUPABASE_URL = os.environ["SUPABASE_URL"].rstrip("/")
JWKS_URL = f"{SUPABASE_URL}/auth/v1/.well-known/jwks.json"
_jwk_client = jwt.PyJWKClient(JWKS_URL)


def _anon_key() -> str:
    """Read lazily, not at import time - lets the rest of this app (and
    its tests) start up and be exercised even before SUPABASE_ANON_KEY is
    set, failing only the specific request that actually needed it."""
    key = os.environ.get("SUPABASE_ANON_KEY")
    if not key:
        raise HTTPException(500, "SUPABASE_ANON_KEY is not configured")
    return key

COOKIE_NAME = "session"
COOKIE_MAX_AGE_SECONDS = 60 * 60  # matches Supabase's default 1h access-token lifetime

# Browsers vary in how strictly they enforce the Secure cookie attribute on
# "localhost" over plain http:// during local development, so COOKIE_SECURE
# defaults to false to guarantee local dev works consistently everywhere.
# A Vercel + Cloud Run deployment (both real HTTPS, genuinely cross-site) MUST
# set COOKIE_SECURE=true - a cross-site cookie needs SameSite=None, and
# SameSite=None is only legal paired with Secure, so both flip together.
COOKIE_SECURE = os.environ.get("COOKIE_SECURE", "false").lower() == "true"
COOKIE_SAMESITE = "none" if COOKIE_SECURE else "lax"

router = APIRouter()


class SignupRequest(BaseModel):
    name: str
    email: EmailStr
    password: str


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


async def _supabase_auth_post(path: str, json: dict, params: dict | None = None) -> dict:
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.post(
            f"{SUPABASE_URL}/auth/v1/{path}",
            headers={"apikey": _anon_key(), "Content-Type": "application/json"},
            params=params,
            json=json,
        )
    body = resp.json()
    if resp.status_code >= 400:
        detail = body.get("error_description") or body.get("msg") or body.get("error") or resp.text
        raise HTTPException(resp.status_code, detail)
    return body


def _set_session_cookie(response: Response, access_token: str) -> None:
    response.set_cookie(
        COOKIE_NAME,
        access_token,
        httponly=True,
        secure=COOKIE_SECURE,
        samesite=COOKIE_SAMESITE,
        max_age=COOKIE_MAX_AGE_SECONDS,
        path="/",
    )


@router.post("/auth/signup")
async def signup(req: SignupRequest, response: Response) -> dict:
    """EXAMPLE:
        POST /auth/signup {"name": "Jamie Lee", "email": "jamie@example.com", "password": "..."}
        -> {"customer_id": "C004", "name": "Jamie Lee"}  (session cookie set)
    """
    result = await _supabase_auth_post("signup", {"email": req.email, "password": req.password})
    user = result.get("user")
    access_token = result.get("access_token")
    if not user:
        raise HTTPException(500, "Supabase signup returned no user")
    if not access_token:
        # Email confirmation is required on this project - see module docstring.
        raise HTTPException(202, "Account created - check your email to confirm before logging in")

    customer = await db.create_customer(name=req.name, email=req.email, auth_user_id=user["id"])
    _set_session_cookie(response, access_token)
    return {"customer_id": customer["customer_id"], "name": customer["name"]}


@router.post("/auth/login")
async def login(req: LoginRequest, response: Response) -> dict:
    """EXAMPLE:
        POST /auth/login {"email": "alex.r@example.com", "password": "..."}
        -> {"customer_id": "C001", "name": "Alex Rivera"}  (session cookie set)
    """
    result = await _supabase_auth_post(
        "token", {"email": req.email, "password": req.password}, params={"grant_type": "password"}
    )
    access_token = result["access_token"]
    user = result["user"]

    customer = await db.get_customer_by_auth_id(user["id"])
    if customer is None:
        raise HTTPException(404, "This account has no linked customer profile")

    _set_session_cookie(response, access_token)
    return {"customer_id": customer["customer_id"], "name": customer["name"]}


@router.post("/auth/logout")
async def logout(response: Response) -> dict:
    response.delete_cookie(COOKIE_NAME, path="/")
    return {"status": "logged_out"}


@router.get("/auth/me")
async def me(request: Request) -> dict:
    """Lets the frontend check "am I logged in" on page load without
    triggering a 401-driven redirect - see get_current_customer for the
    version that DOES raise, used by every actually-protected endpoint."""
    customer = await get_current_customer(request)
    return {"customer_id": customer["customer_id"], "name": customer["name"], "tier": customer["tier"]}


@router.post("/auth/agent-login")
async def agent_login(req: LoginRequest, response: Response) -> dict:
    """A separate login path for support staff - deliberately NOT the same
    endpoint as /auth/login. Reusing /auth/login would mean checking
    "does this auth user have a customer row, and if not, a staff row" on
    every request, blurring exactly the identity boundary this whole
    design exists to enforce. The staff dashboard (frontend) calls this
    one; the customer chat UI never does.

    EXAMPLE:
        POST /auth/agent-login {"email": "agent.morgan@example.com", "password": "..."}
        -> {"staff_id": "S001", "name": "Morgan Reyes"}  (session cookie set)
    """
    result = await _supabase_auth_post(
        "token", {"email": req.email, "password": req.password}, params={"grant_type": "password"}
    )
    access_token = result["access_token"]
    user = result["user"]

    agent = await db.get_staff_by_auth_id(user["id"])
    if agent is None:
        raise HTTPException(404, "This account is not a support agent")

    _set_session_cookie(response, access_token)
    return {"staff_id": agent["staff_id"], "name": agent["name"]}


@router.get("/auth/agent-me")
async def agent_me(request: Request) -> dict:
    """Staff equivalent of /auth/me - lets the dashboard check "am I
    logged in as an agent" on page load without a 401-driven redirect."""
    agent = await get_current_agent(request)
    return {"staff_id": agent["staff_id"], "name": agent["name"]}


def _verify_session(request: Request) -> str:
    """Verifies the session cookie's JWT and returns the Supabase auth
    user id it was issued to (the `sub` claim). Shared by both
    get_current_customer and get_current_agent - a verified JWT only
    proves WHO Supabase says this is, not which role (customer vs staff)
    that identity has; each caller does its own lookup into the table
    that actually defines its role."""
    token = request.cookies.get(COOKIE_NAME)
    if not token:
        raise HTTPException(401, "Not authenticated")

    try:
        signing_key = _jwk_client.get_signing_key_from_jwt(token)
        # A small leeway on the iat/exp/nbf checks tolerates ordinary clock
        # drift between this server and Supabase's token-issuing clock -
        # standard practice for any distributed JWT verification, not
        # specific to this project.
        payload = jwt.decode(
            token, signing_key.key, algorithms=["ES256"], audience="authenticated", leeway=30,
        )
    except jwt.PyJWTError as e:
        raise HTTPException(401, f"Invalid session: {e}")
    return payload["sub"]


async def get_current_customer(request: Request) -> dict:
    """FastAPI dependency - add `customer=Depends(get_current_customer)` to
    any endpoint that should require a CUSTOMER login. Raises 401 if the
    session is invalid, or if the verified identity has no customer
    profile (e.g. a staff-only account)."""
    auth_user_id = _verify_session(request)
    customer = await db.get_customer_by_auth_id(auth_user_id)
    if customer is None:
        raise HTTPException(401, "No customer profile for this session")
    return customer


async def get_current_agent(request: Request) -> dict:
    """FastAPI dependency for STAFF-only endpoints (the approval dashboard).
    A customer session - even a valid, logged-in one - gets 403 here,
    because customers are never rows in the staff table (see
    link_staff_accounts.py for how a staff account actually gets created -
    admin-provisioned only, no self-signup)."""
    auth_user_id = _verify_session(request)
    agent = await db.get_staff_by_auth_id(auth_user_id)
    if agent is None:
        raise HTTPException(403, "This account is not a support agent")
    return agent
