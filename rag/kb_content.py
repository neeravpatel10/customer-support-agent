r"""
============================================================================
 kb_content.py  -  The support knowledge base corpus
============================================================================

WHAT THIS FILE IS
    ~28 realistic support articles - runbooks, policies, troubleshooting
    guides - spanning every category the support agents handle.

WHY IT NEEDS TO BE THIS BIG
    A few one-liners are not enough to show hybrid retrieval or reranking
    meaningfully. That needs:
      - enough TEXT per article that chunk_size=800 actually produces
        multiple chunks (so chunking is a real step, not a no-op)
      - enough OVERLAP in topic between articles that a cross-encoder
        reranker has real work to do separating "close but not quite" from
        "actually the best answer"
      - some EXACT-MATCH terms (error codes, policy IDs) that pure dense
        embedding search structurally struggles with - the reason hybrid
        (BM25 + dense) beats dense-only here.

    EXAMPLE of the exact-match problem this corpus is built to expose:
        Query: "what does error VPN-4092 mean"
        Dense-only search: VPN-4092 looks like noise to an embedding model -
            "VPN-4091" and "VPN-4092" embed almost identically, so the wrong
            article can easily outrank the right one.
        BM25 catches the literal token "VPN-4092" and ranks the correct
            article first regardless of embedding similarity.

USED BY
    rag/ingest.py    - chunks and upserts every article below
    rag/retrieve.py  - never imports this directly; it only ever talks to
                       the Pinecone index ingest.py built from this file
============================================================================
"""

# Each article: id, title, category (matches the agent categories),
# and body text long enough to split into 2-4 chunks at chunk_size=800.
ARTICLES = [
    # ── Account ──────────────────────────────────────────────────────────
    {
        "id": "KB-001",
        "title": "How to reset your password",
        "category": "account",
        "body": (
            "If you've forgotten your password or need to reset it for security reasons, "
            "go to Settings > Security > Reset Password from any logged-in session, or use "
            "the 'Forgot password' link on the sign-in page if you're locked out entirely. "
            "Enter the email address associated with your account and check your inbox for "
            "a reset link. The link is valid for 24 hours from the time it was sent - after "
            "that it expires and you'll need to request a new one. \n\n"
            "If you don't receive the email within a few minutes, check your spam or "
            "promotions folder first. Corporate email systems sometimes quarantine "
            "automated password-reset emails, especially on first contact from our domain. "
            "If it still hasn't arrived after 15 minutes, confirm the email on file is "
            "correct by asking a teammate with admin access to check the account settings, "
            "since we cannot disclose the email on file over chat for security reasons. \n\n"
            "Once you click the reset link, you'll be asked to enter a new password meeting "
            "our minimum requirements: at least 12 characters, one number, one symbol. "
            "Passwords are checked against a breached-password list at set time - if your "
            "chosen password has appeared in a known data breach, you'll be asked to choose "
            "a different one even if it otherwise meets the length and complexity rules. "
            "After a successful reset, all other active sessions are signed out automatically "
            "as a security precaution, so you may need to sign back in on other devices."
        ),
    },
    {
        "id": "KB-002",
        "title": "Enabling two-factor authentication",
        "category": "account",
        "body": (
            "Two-factor authentication (2FA) adds a second verification step at sign-in, "
            "using a time-based one-time code from an authenticator app in addition to your "
            "password. We support TOTP apps like Google Authenticator, Authy, and 1Password - "
            "any app implementing the standard RFC 6238 algorithm will work. \n\n"
            "To enable it: go to Settings > Security > Two-Factor Authentication and click "
            "Enable. You'll see a QR code - scan it with your authenticator app, then enter "
            "the six-digit code it generates to confirm the pairing. Save the ten backup "
            "codes shown immediately after setup; each one can be used once if you lose "
            "access to your authenticator app, and they will not be shown again. \n\n"
            "If a customer is locked out because they lost both their authenticator app and "
            "their backup codes, account recovery requires identity verification through a "
            "separate secure process - this cannot be resolved through chat support and must "
            "be escalated. Enterprise accounts can enforce 2FA for all members under "
            "Settings > Organization > Security Policy, which is recommended for any account "
            "handling customer data."
        ),
    },
    {
        "id": "KB-003",
        "title": "Deleting your account and data retention",
        "category": "account",
        "body": (
            "Account deletion is permanent and cannot be undone after the 30-day grace "
            "period. To start the process, go to Settings > Account > Delete Account. "
            "You'll be asked to confirm your password and, for accounts with an active "
            "subscription, whether you want to cancel immediately or let the current "
            "billing period run out first. \n\n"
            "During the 30-day grace period your account is deactivated but not deleted - "
            "signing back in during this window fully restores it with no data loss. After "
            "30 days, all account data is permanently purged from production systems: "
            "profile information, saved settings, and usage history. Billing records are "
            "retained separately for 7 years as required for tax and audit compliance, even "
            "after account deletion - this is a legal requirement, not a product choice, and "
            "cannot be adjusted per customer. \n\n"
            "Enterprise accounts with multiple seats require the account owner (not just any "
            "admin) to initiate deletion, and all other members are notified by email when "
            "deletion is scheduled."
        ),
    },

    # ── Technical ────────────────────────────────────────────────────────
    {
        "id": "KB-010",
        "title": "VPN connection troubleshooting",
        "category": "technical",
        "body": (
            "If a customer reports VPN connection failures or drops, work through these "
            "steps in order before escalating: \n"
            "1. Confirm their base internet connection is stable - ask them to try loading "
            "a normal website first. \n"
            "2. Restart the VPN client application fully (not just reconnect) - a stale "
            "client process is the most common cause. \n"
            "3. Try a different server region from the region picker - if the issue is "
            "isolated to one region, it's likely an infrastructure issue on our side, not "
            "their device. \n"
            "4. Temporarily disable local firewall or antivirus software known to interfere "
            "with VPN protocols, then reconnect. \n"
            "5. As a last resort, uninstall and reinstall the VPN client - this resolves "
            "most corrupted-config issues. \n\n"
            "Error code VPN-4092 specifically means the client's certificate has expired "
            "and needs re-issuing from Settings > VPN > Regenerate Certificate - this is "
            "different from a general connection failure and steps 1-5 above will not fix "
            "it. Error code VPN-4091 means a region is temporarily at capacity - the fix "
            "there is simply picking a different region, not regenerating anything. \n\n"
            "If none of the above resolves it and there's no known active incident on the "
            "affected region (check system status first), create a technical ticket with "
            "severity 'high' and include the exact error code, the client OS, and which "
            "region they were connecting to."
        ),
    },
    {
        "id": "KB-011",
        "title": "API rate limits and error 429 handling",
        "category": "technical",
        "body": (
            "Every plan tier has a per-minute API rate limit: Starter is 100 requests per "
            "minute, Pro is 1,000 requests per minute, and Enterprise is 10,000 requests "
            "per minute with custom limits available on request for high-volume "
            "integrations. Limits are enforced per API key, not per account, so an account "
            "with multiple keys has the limit applied to each key independently. \n\n"
            "When a client exceeds their limit, the API returns HTTP 429 Too Many Requests "
            "with a Retry-After header indicating how many seconds to wait before retrying. "
            "Well-behaved clients should implement exponential backoff rather than retrying "
            "immediately - hammering the API immediately after a 429 will simply produce "
            "more 429s and can trigger a temporary IP-level throttle on top of the key-level "
            "limit, which takes longer to clear. \n\n"
            "If a customer reports hitting rate limits during expected-normal usage, check "
            "whether they're on the correct plan tier for their actual traffic volume before "
            "assuming it's a bug - the most common cause by far is simply outgrowing the "
            "Starter tier's 100 req/min limit. If they are already on Enterprise and still "
            "hitting limits, that's a genuine ticket for the platform team to review custom "
            "limits, not something support can resolve directly."
        ),
    },
    {
        "id": "KB-012",
        "title": "Dashboard loading slowly or timing out",
        "category": "technical",
        "body": (
            "Dashboard performance issues usually fall into one of three categories. \n\n"
            "First, browser-side: ask the customer to hard-refresh (Ctrl+Shift+R or "
            "Cmd+Shift+R) and, if that doesn't help, try an incognito/private window to "
            "rule out a browser extension interfering with page load. Extensions that "
            "block or modify network requests (ad blockers, privacy tools) are a common "
            "and easily overlooked cause. \n\n"
            "Second, account-scale: accounts with very large datasets (typically enterprise "
            "accounts with years of history) can see genuinely slower dashboard loads "
            "because more data is being aggregated on each page load. This isn't a bug, but "
            "if load times exceed 10 seconds consistently, it's worth flagging to "
            "engineering as a candidate for pagination or lazy-loading improvements. \n\n"
            "Third, platform-wide: check system status first - if the dashboard service "
            "itself is degraded, individual troubleshooting won't help and the customer "
            "should simply be told about the known incident and given an ETA if one exists. "
            "Never troubleshoot browser-side or account-scale causes while there's an active "
            "platform incident affecting the same service - confirm status first, every time."
        ),
    },
    {
        "id": "KB-013",
        "title": "Webhook delivery failures",
        "category": "technical",
        "body": (
            "Webhooks are retried automatically on failure using exponential backoff: "
            "immediately, then 1 minute, 5 minutes, 30 minutes, and finally 2 hours after "
            "the original attempt. After 5 failed attempts the webhook is marked as failed "
            "and no further retries are made - the customer must manually trigger a resend "
            "from Settings > Webhooks > Delivery Log. \n\n"
            "The most common cause of failure is the receiving endpoint returning a non-2xx "
            "status code, timing out (our timeout is 10 seconds), or having an expired/"
            "invalid TLS certificate. Ask the customer to check their endpoint's own request "
            "logs for the timestamp of the failed delivery - our delivery log shows the "
            "response code we received (or 'timeout' if none), which usually points "
            "directly at the cause. \n\n"
            "If a customer reports webhooks simply never arriving with no failed-delivery "
            "record at all (not even a logged failure), verify the webhook URL is configured "
            "correctly and that the specific event type they're expecting is actually "
            "enabled in their webhook subscription settings - a surprisingly common cause is "
            "the customer expecting an event type they never subscribed to."
        ),
    },
    {
        "id": "KB-014",
        "title": "SSO / SAML login failures for enterprise accounts",
        "category": "technical",
        "body": (
            "Enterprise accounts using SAML single sign-on occasionally see login failures "
            "after an identity provider (IdP) configuration change on the customer's side - "
            "this is the single most common cause and should be checked first. Ask whether "
            "anyone on their IT team recently rotated SAML certificates, changed the IdP "
            "metadata URL, or modified attribute mappings. \n\n"
            "A 'signature validation failed' error almost always means our stored copy of "
            "their IdP's signing certificate is out of date relative to what the IdP is now "
            "using - this requires re-uploading fresh IdP metadata from "
            "Settings > Organization > SSO Configuration, which requires org-admin access on "
            "our side. \n\n"
            "An 'attribute mapping error' means the SAML assertion the IdP sent doesn't "
            "contain a field we expect (typically email or a unique user ID) - this is a "
            "configuration issue on the customer's IdP side, not something we can fix "
            "remotely, though we can advise which attribute names we expect. \n\n"
            "SSO issues affecting an entire organization (not just one user) should be "
            "treated as high priority regardless of the individual customer's plan tier, "
            "since it blocks every member of that organization from signing in at once."
        ),
    },

    # ── Billing ──────────────────────────────────────────────────────────
    {
        "id": "KB-020",
        "title": "Refund policy for annual and monthly plans",
        "category": "billing",
        "body": (
            "Refund eligibility depends on plan type and how much time has passed since "
            "purchase. Annual plans are eligible for a full refund within 15 days of "
            "purchase, and a 50% refund between 15 and 30 days. After 30 days, annual plans "
            "are not eligible for a refund under standard policy. \n\n"
            "Monthly plans are refunded on a prorated basis for unused days remaining in the "
            "current billing cycle - there is no 15/30-day distinction for monthly plans "
            "since the commitment period is already short. \n\n"
            "Enterprise plans require account manager approval for any refund regardless of "
            "timing, because enterprise contracts typically include custom terms negotiated "
            "outside the standard policy - never process an enterprise refund without "
            "confirming the contract terms first. \n\n"
            "Refunds that ARE approved are returned to the original payment method and "
            "typically appear within 5-7 business days, though this can vary by the "
            "customer's card issuer or bank. Store credit is not offered as an alternative "
            "to a cash refund unless the customer explicitly requests it and the order "
            "qualifies for a refund in the first place - store credit cannot be issued for "
            "an order that's already outside the refund window."
        ),
    },
    {
        "id": "KB-021",
        "title": "Understanding your invoice and line items",
        "category": "billing",
        "body": (
            "Invoices are generated at the start of each billing cycle and itemize every "
            "charge: the base plan fee, any add-ons (like extra storage), prorated charges "
            "from mid-cycle upgrades, and applicable tax. Add-ons purchased mid-cycle are "
            "charged immediately at a prorated rate for the remainder of the current cycle, "
            "then billed at full rate starting the following cycle. \n\n"
            "A common point of confusion is seeing two charges close together after an "
            "upgrade - one small prorated charge for the remainder of the old cycle at the "
            "new rate, and then the next full invoice at the new rate. This is expected "
            "billing behavior, not a duplicate charge, but it's worth explaining clearly "
            "since it looks like an error at a glance. \n\n"
            "Tax is calculated based on the billing address on file, not the customer's "
            "actual location, so customers who've moved should update their billing address "
            "under Settings > Billing > Address to ensure correct tax calculation on future "
            "invoices - past invoices are not retroactively adjusted for an address change."
        ),
    },
    {
        "id": "KB-022",
        "title": "Upgrading or downgrading your plan",
        "category": "billing",
        "body": (
            "To change plans, go to Account > Billing > Change Plan. Upgrades take effect "
            "immediately - the customer gets access to the higher tier's features right "
            "away, and is charged a prorated amount for the remainder of the current billing "
            "cycle at the new rate, as described in the invoice article. \n\n"
            "Downgrades are different: they take effect at the START of the next billing "
            "cycle, not immediately, so the customer keeps their current tier's features "
            "(and pays the current rate) until the cycle ends. This is intentional - it "
            "means a customer can't be charged the higher rate for the current cycle and "
            "then immediately lose access to what they paid for. \n\n"
            "If a downgrade would put the account over a limit on the new tier (for example, "
            "too many active users for a smaller plan), the downgrade is blocked with a "
            "clear error message until the customer resolves the limit themselves - it is "
            "never auto-resolved by removing users or data on our side."
        ),
    },
    {
        "id": "KB-023",
        "title": "Failed payment and dunning process",
        "category": "billing",
        "body": (
            "When a scheduled payment fails (expired card, insufficient funds, bank "
            "decline), we retry automatically three times over 7 days: on day 1, day 4, and "
            "day 7 after the original failure. The customer receives an email notification "
            "after each failed attempt with a link to update their payment method. \n\n"
            "The account remains fully active during this 7-day retry window - service is "
            "NOT interrupted just because one payment attempt failed. If all three retries "
            "fail, the account is moved to 'past due' status on day 8, and enters a 14-day "
            "grace period during which the customer retains access but sees a persistent "
            "banner prompting them to update payment. \n\n"
            "If payment still hasn't been resolved by the end of the grace period (day 22 "
            "from the original failure), the account is automatically downgraded to the "
            "free tier - data is preserved, but paid features become unavailable until "
            "payment is updated and the plan is manually re-selected. Accounts are never "
            "deleted or data purged solely due to failed payment."
        ),
    },

    # ── Returns ──────────────────────────────────────────────────────────
    {
        "id": "KB-030",
        "title": "Return process for physical hardware orders",
        "category": "returns",
        "body": (
            "Physical hardware orders (not subscription plans) are eligible for return "
            "within 14 days of delivery. To start a return, the customer submits a return "
            "request through Settings > Orders > Return Item, selecting the reason and the "
            "item's condition. \n\n"
            "Once approved, a prepaid shipping label is generated and emailed within 24 "
            "hours. The returned item must be postmarked (dropped off with the courier, not "
            "just labeled) within 14 days of the return being approved - not 14 days from "
            "delivery, which is a separate deadline for STARTING the return. \n\n"
            "Item condition affects refund amount: 'unopened' and 'like_new' items receive "
            "a full refund. 'used' items receive a 20% restocking deduction. 'damaged' items "
            "(damage not caused by shipping) are refunded at 50% or may be declined "
            "entirely at support's discretion if the damage is severe - use judgment and "
            "escalate ambiguous cases rather than deciding unilaterally. \n\n"
            "Refunds for approved returns are issued within 5-7 business days after the "
            "item is received and inspected at our warehouse, not at the time the return is "
            "approved - approval starts the shipping process, not the refund."
        ),
    },
    {
        "id": "KB-031",
        "title": "Scheduling a courier pickup for a return",
        "category": "returns",
        "body": (
            "Customers with an approved return can choose to drop off their package "
            "themselves using the prepaid label, or schedule a courier pickup from their "
            "address instead. Pickup is available Monday through Saturday, with a standard "
            "9am-5pm time window - we cannot currently offer narrower time windows or "
            "weekend-only pickup. \n\n"
            "Pickups must be scheduled at least 1 business day in advance and can be booked "
            "up to 10 days out. If a customer misses a scheduled pickup (not home, package "
            "not ready), it can be rescheduled once at no charge; a second missed pickup "
            "requires the customer to drop off the package themselves instead, since repeat "
            "missed pickups are a real cost to the courier partnership. \n\n"
            "A tracking link is provided once pickup is scheduled, and the RMA (return "
            "authorization) status updates automatically once the courier scans the package "
            "at pickup - this can take a few hours to reflect after the actual pickup time."
        ),
    },
    {
        "id": "KB-032",
        "title": "Subscription plans are not eligible for the returns process",
        "category": "returns",
        "body": (
            "A recurring point of confusion: customers sometimes use the word 'return' when "
            "they mean 'cancel and refund my subscription.' The physical returns process "
            "(RMA, shipping labels, pickup) only applies to physical hardware orders - "
            "software subscription plans are never physically returned since there's "
            "nothing to ship back. \n\n"
            "If a customer requests a 'return' for a subscription plan, this should be "
            "redirected to the billing team's refund process instead, following the refund "
            "policy article - do not attempt to process a subscription cancellation through "
            "check_return_eligibility or initiate_return, since those tools operate on "
            "physical order records and will return an error or incorrect result for a "
            "subscription order ID. \n\n"
            "The distinction matters for routing: any request involving a physical product "
            "(hardware, merchandise) goes to returns; any request involving a subscription, "
            "plan, or recurring charge goes to billing, even if the customer's own wording "
            "says 'return.'"
        ),
    },

    # ── Escalation / policy ──────────────────────────────────────────────
    {
        "id": "KB-040",
        "title": "When to escalate to a human agent",
        "category": "escalation",
        "body": (
            "Most requests should be resolved by the appropriate specialist without human "
            "escalation. Escalate to a human agent when any of the following apply: the "
            "customer explicitly asks for a human or a manager; the same issue has recurred "
            "3 or more times for the same customer without resolution; the request involves "
            "a legal, compliance, or security concern that support tooling isn't equipped to "
            "resolve; or the customer is clearly frustrated (repeated complaints, escalating "
            "tone) regardless of whether the underlying issue is technically simple. \n\n"
            "Enterprise and VIP-tier customers should always be routed to a senior-tier "
            "agent when escalated, never a standard-tier agent, regardless of queue depth - "
            "it's better for a VIP customer to wait slightly longer for the right tier of "
            "agent than to be handled by the wrong tier quickly. \n\n"
            "When escalating, always write detailed handoff notes: what the issue is, what "
            "has already been tried, and the customer's current sentiment. A human agent "
            "picking up a vague handoff (\"customer has a billing problem\") wastes time "
            "re-asking questions the customer already answered, which makes the experience "
            "worse, not better."
        ),
    },
    {
        "id": "KB-041",
        "title": "Priority levels and expected response times",
        "category": "escalation",
        "body": (
            "Every ticket is assigned a priority level that determines expected response "
            "time, not resolution time. Urgent priority (enterprise customers with a full "
            "service outage, or any customer facing data loss risk) targets a response "
            "within 15 minutes. High priority (premium customers, billing disputes over "
            "$200, security concerns of any kind) targets a response within 2 hours. Medium "
            "priority (standard customers, most billing and technical issues) targets same-"
            "business-day response. Low priority (general questions, feature requests) "
            "targets response within 2 business days. \n\n"
            "Priority can be upgraded mid-conversation if new information changes the "
            "picture - for example, a medium-priority billing question that turns out to "
            "involve a security concern (compromised payment method) should be immediately "
            "upgraded to high priority regardless of the customer's original plan tier. "
            "Priority should never be silently downgraded without informing the customer why."
        ),
    },
    {
        "id": "KB-042",
        "title": "Handling angry or frustrated customers",
        "category": "escalation",
        "body": (
            "When a customer is visibly frustrated, the technical resolution matters less "
            "than the tone of the response, at least initially. Acknowledge the frustration "
            "explicitly before diving into troubleshooting steps - a response that jumps "
            "straight to \"have you tried restarting\" without first acknowledging the "
            "customer's frustration reads as dismissive even if the advice is correct. \n\n"
            "Never argue with a customer about whether their frustration is justified. Even "
            "if the underlying issue is a misunderstanding on the customer's part rather "
            "than an actual product problem, the frustration itself is real and should be "
            "acknowledged before any correction is offered. \n\n"
            "If a customer uses language suggesting they're considering canceling or "
            "leaving a negative public review, this is itself a signal to escalate "
            "regardless of how technically minor the underlying issue is - retention-risk "
            "signals should be treated as their own priority category, separate from the "
            "technical severity of whatever prompted the conversation."
        ),
    },

    # ── Cross-cutting: security & compliance ────────────────────────────
    {
        "id": "KB-050",
        "title": "Handling requests to disclose customer data",
        "category": "account",
        "body": (
            "Support agents should never disclose account details (email on file, payment "
            "method details, IP addresses, other users on a shared account) to someone who "
            "has not been verified as the account owner or an authorized admin on an "
            "enterprise account. \n\n"
            "Verification for individual accounts is done by confirming the customer can "
            "access the email on file (e.g., by completing a password reset flow), or by "
            "matching account details they provide (recent order IDs, exact signup date) "
            "against our records - never by simply asking \"can you confirm your email\" and "
            "accepting whatever they say at face value. \n\n"
            "Requests claiming to be from law enforcement, a lawyer, or a government agency "
            "must be escalated immediately without any data disclosed through the normal "
            "support channel - these requests go through a separate legal process regardless "
            "of how urgent they claim to be. This is a hard rule with no discretion for "
            "individual agents to make exceptions."
        ),
    },
    {
        "id": "KB-051",
        "title": "GDPR and data export requests",
        "category": "account",
        "body": (
            "Under GDPR and similar regional data protection laws, customers can request a "
            "full export of their personal data at any time via Settings > Privacy > "
            "Export My Data. The export is generated asynchronously and emailed as a "
            "download link within 30 days, as required by law - in practice it's almost "
            "always ready within 48 hours, but the 30-day figure is the legal maximum, not "
            "the target. \n\n"
            "The export includes profile data, billing history, and support ticket history, "
            "but does NOT include data belonging to other users even if they're on a shared "
            "enterprise account - each user can only export their own data, not the "
            "organization's aggregate data, which requires the account owner specifically. \n\n"
            "If a customer reports their export link has expired (links are valid for 7 "
            "days after generation for security), simply direct them to request a new "
            "export rather than trying to resend the same link - expired links cannot be "
            "reactivated."
        ),
    },

    # ── Technical: incident-specific ────────────────────────────────────
    {
        "id": "KB-060",
        "title": "Error VPN-4092: certificate expired",
        "category": "technical",
        "body": (
            "Error code VPN-4092 means the VPN client's authentication certificate has "
            "expired. This is a client-side certificate renewal issue, not a server-side "
            "incident, and affects only the individual customer seeing it - it should never "
            "be treated as a platform-wide outage. \n\n"
            "The fix: have the customer go to Settings > VPN > Regenerate Certificate. This "
            "issues a new certificate valid for 12 months. They'll need to fully restart "
            "their VPN client after regenerating - simply reconnecting without restarting "
            "the client process often still uses the cached expired certificate and fails "
            "again. \n\n"
            "This is distinct from error VPN-4091 (region at capacity, fixed by switching "
            "regions) and from a general connection failure (fixed by the standard "
            "5-step VPN troubleshooting process) - do not apply the general troubleshooting "
            "steps for a VPN-4092 error, since restarting the client or trying different "
            "servers will not fix an expired certificate."
        ),
    },
    {
        "id": "KB-061",
        "title": "Error VPN-4091: region at capacity",
        "category": "technical",
        "body": (
            "Error code VPN-4091 means the specific server region the customer selected is "
            "temporarily at capacity and not accepting new connections. This is different "
            "from an outage - the region is up and serving existing connections, just not "
            "accepting new ones until load decreases. \n\n"
            "The fix is simple: have the customer select a different region from the region "
            "picker. There is no need to regenerate certificates, restart the client, or "
            "check firewall settings for this specific error - none of that addresses "
            "capacity. \n\n"
            "If a customer reports VPN-4091 on multiple different regions in a short period, "
            "that's unusual enough to warrant checking system status for a broader "
            "infrastructure issue rather than continuing to suggest more region switches - "
            "capacity issues on one region are normal and expected occasionally; capacity "
            "issues across many regions simultaneously usually indicates something bigger."
        ),
    },
    {
        "id": "KB-062",
        "title": "Payments service degraded incidents",
        "category": "technical",
        "body": (
            "When the payments service shows degraded status, new transactions may be slow "
            "or intermittently fail, but existing subscriptions and previously-processed "
            "payments are not affected retroactively - a degraded payments service does not "
            "mean past charges are wrong or at risk. \n\n"
            "During a payments incident, customers attempting to upgrade a plan, add a "
            "payment method, or process a manual charge may see errors or long load times. "
            "The correct guidance is to ask them to wait and retry once the incident is "
            "resolved rather than repeatedly retrying, since repeated retries during a "
            "degraded state can occasionally create duplicate pending transactions that "
            "need manual cleanup afterward. \n\n"
            "If a customer reports being charged twice during a known payments incident "
            "window, this should be treated as an expected side effect worth proactively "
            "checking for, not dismissed - check their billing history for duplicate "
            "charges with near-identical timestamps and process a refund for the duplicate "
            "without requiring the customer to prove it happened."
        ),
    },

    # ── Billing: edge cases ──────────────────────────────────────────────
    {
        "id": "KB-070",
        "title": "Refunds for enterprise contracts require account manager approval",
        "category": "billing",
        "body": (
            "Enterprise plans are governed by individually negotiated contracts that often "
            "include custom refund terms different from the standard 15/30-day policy. "
            "Support should never process or promise an enterprise refund based on the "
            "standard policy article alone - always confirm with the account's assigned "
            "account manager first, since the actual contract terms take precedence. \n\n"
            "If the account manager is unavailable and the customer needs an urgent answer, "
            "it's acceptable to tell them a refund is being reviewed and will be confirmed "
            "within 1 business day, but never to commit to a specific refund amount or "
            "timeline before the account manager has actually confirmed the contract terms. \n\n"
            "This applies even for enterprise customers who are also individually "
            "frustrated or threatening to churn - urgency from the customer doesn't change "
            "the requirement to verify contract terms first; it just means the verification "
            "should happen as fast as possible, not be skipped."
        ),
    },
    {
        "id": "KB-071",
        "title": "Duplicate charge disputes",
        "category": "billing",
        "body": (
            "When a customer disputes a charge as a duplicate, first check their billing "
            "history for two charges with the same amount close together in time - this "
            "confirms or rules out an actual duplicate quickly before further "
            "investigation. \n\n"
            "Genuine duplicates most commonly occur from: a known payments incident (see "
            "the payments degraded incidents article), a customer accidentally submitting "
            "a plan-change request twice due to a slow-loading page, or occasionally a "
            "webhook-retry-related billing sync issue on our side. \n\n"
            "If a genuine duplicate is confirmed, refund the duplicate charge directly - "
            "this does not require the standard 15/30-day refund-window check, since it's "
            "correcting a billing error, not processing a customer-requested refund. If no "
            "duplicate is found in the billing history but the customer is certain they "
            "were charged twice, ask for their bank/card statement showing both charges "
            "before proceeding further, since our records are the authoritative source for "
            "what we actually charged."
        ),
    },

    # ── Returns: edge cases ──────────────────────────────────────────────
    {
        "id": "KB-080",
        "title": "Damaged-in-shipping vs. damaged-by-customer",
        "category": "returns",
        "body": (
            "When a customer reports a damaged item, the return reason matters for how "
            "it's handled. Damage clearly caused by shipping (crushed box, visible impact "
            "damage matching the packaging) should be treated generously - offer a full "
            "replacement or refund without requiring the customer to prove fault, since "
            "shipping damage is not the customer's responsibility. \n\n"
            "Damage that appears to be from normal use or customer handling (not consistent "
            "with a shipping incident) falls under the standard 'damaged' condition "
            "category in the returns policy, which is refunded at 50% or may be declined "
            "for severe cases - this requires more judgment than shipping damage, and "
            "ambiguous cases should be escalated rather than decided unilaterally by a "
            "single agent. \n\n"
            "Ask for a photo of the damage and the packaging when possible - it usually "
            "makes the distinction between shipping damage and use damage obvious, and "
            "protects both the customer and the company by documenting the actual "
            "condition rather than relying on a verbal description alone."
        ),
    },
]
