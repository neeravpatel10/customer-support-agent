r"""
============================================================================
 setup.py  -  One-command project setup
============================================================================

WHAT THIS DOES
    Runs these setup steps, in the right order, as ONE command:
        1. seed.py              - creates the tables (schema.sql) and
                                   seeds customers/orders
        2. link_demo_accounts.py - creates real Supabase Auth logins for
                                   each seeded customer and links them

    Both scripts are already safe to re-run (ON CONFLICT DO UPDATE / SKIP
    if already linked) - running this twice does not duplicate anything.

BEFORE RUNNING THIS - do these once
    1. Create your OWN Supabase project: https://supabase.com -> New Project
       (any name, any region, any password - just remember the password)
    2. Project Settings -> Database -> Connection string -> "Transaction
       pooler" tab (port 6543, NOT "Direct connection") -> copy it
    3. Project Settings -> API -> copy the Project URL, the "anon public"
       key, and the "service_role" key (keep this one secret - it can
       bypass every access rule on your project)
    4. cp .env.example .env, then fill in:
         DATABASE_URL              (the connection string from step 2)
         SUPABASE_URL               (the Project URL from step 3)
         SUPABASE_ANON_KEY          (the anon key from step 3)
         SUPABASE_SERVICE_ROLE_KEY  (the service_role key from step 3)
         DEMO_PASSWORD              (password for the demo customer logins)
         STAFF_PASSWORD             (password for link_staff_accounts.py)
       plus at least one of ANTHROPIC_API_KEY / GOOGLE_API_KEY, or have
       Ollama running locally (needs no key).

RUN IT
    uv sync
    uv run python setup.py
    uv run python run.py          (starts the actual server)

WHY YOUR OWN SUPABASE PROJECT
    A shared one would mean every user sees (and can overwrite) every other
    user's conversations, tickets, and login accounts the moment more than
    one person runs this at once. Free Supabase projects cost nothing.
============================================================================
"""

import subprocess
import sys


def _run(script: str) -> None:
    print(f"\n{'=' * 70}\nRunning {script}\n{'=' * 70}")
    result = subprocess.run([sys.executable, script])
    if result.returncode != 0:
        print(f"\n{script} failed (exit code {result.returncode}) - fix the error above and re-run setup.py.")
        sys.exit(result.returncode)


def main() -> None:
    _run("seed.py")
    _run("link_demo_accounts.py")
    print("\nSetup complete. Start the server with: uv run python run.py")


if __name__ == "__main__":
    main()
