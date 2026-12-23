# MeetMind AI v1.2.0 — Production Security Architecture & Audit

## 1. Access Model & Anonymous Workspace Isolation

- **No Login / No Password Gate:** The site is intentionally public — no registration, username, password, or `MEETMIND_ACCESS_PASSWORD`.
- **Automatic Private Workspaces:** Each visitor is assigned an opaque HMAC-SHA256 signed token (`v1.<24-byte-nonce>.<32-byte-hmac>`) stored in browser cookie `mm_ws_token`.
- **Server-Side Ownership Enforcement:** Every database read, search, insert, update, delete, media lookup, SHA-256 duplicate check, reminder acknowledgement, and export strictly filters on server-derived `workspace_id` (`ws_<24 hex>`).
- **Tamper Resistance:**
  - Signatures are verified in constant time using `hmac.compare_digest`.
  - Raw workspace IDs supplied in URLs, query parameters, or tampered cookies are ignored/rejected.
  - Defense-in-depth in `utils/workspace.py` explicitly prevents `legacy_local` from ever being returned when `MEETMIND_USE_LEGACY_LOCAL=false`.

---

## 2. Cookie Security Audit & Honest `HttpOnly` Limitation

| Attribute | Current Status | Notes |
|---|---|---|
| `SameSite` | **`Lax`** (Enforced) | Mitigates CSRF on cross-site requests |
| `Secure` | **Enforced on HTTPS** | Added dynamically when `window.location.protocol === "https:"` |
| `Path` | **`/`** | Applies consistently across the app |
| `Max-Age` | **`2592000` (30 days)** | Preserves workspaces across refreshes and redeploys |
| `HttpOnly` | **NOT enforceable via Streamlit JS bridge** | See limitation & optional reverse-proxy fix below |

> **Honest Technical Disclosure:** Streamlit's Python script runtime executes over WebSockets and does not expose Tornado's HTTP `Set-Cookie` response header directly to user scripts. Therefore, `mm_ws_token` is written client-side via a hidden `st.components.v2` bridge and **cannot carry the `HttpOnly` flag** natively inside Streamlit alone.
>
> **Mitigations already active:**
> 1. Strict `html.escape()` on rendered text and `enableXsrfProtection = true`.
> 2. Opaque HMAC-signed token (reveals zero internal DB IDs, user info, or secrets).
> 3. **Optional Reverse-Proxy `HttpOnly` Upgrade:** If your hosting stack includes Nginx/Caddy in front of Streamlit, issue/rewrite `mm_ws_token` at the proxy layer with `Set-Cookie: mm_ws_token=...; Path=/; Max-Age=2592000; HttpOnly; Secure; SameSite=Lax`.

---

## 3. Data, Media & Secret Protection

- **Server-Side Secrets Only:** `GEMINI_API_KEY` and `MEETMIND_WORKSPACE_SECRET` live only in server env vars (never sent to frontend HTML/JS, never baked into Docker, never committed to Git).
- **Secret Redaction:** `modules/ai_provider.py` scrubs exact API keys and `AIza...` / `sk-...` tokens from HTTP error messages and exceptions.
- **File Upload Validation:** Extension allowlist, MIME compatibility check, size limits (`5 MB` transcript, `50 MB` audio, `200 MB` video, `30 min` max duration), empty-file rejection, magic-byte checks, UUID filenames, and SHA-256 hashing scoped per workspace.
- **Path Traversal Prevention:** `resolve_safe_audio_path`, `resolve_safe_video_path`, and `resolve_safe_backup_path` enforce `.resolve()` + `relative_to(allowed_root)` containment.
- **Admin Backup Restriction:** Global backup/restore is disabled by default (`MEETMIND_ENABLE_ADMIN_BACKUP=false`) in both sidebar routing and the page handler itself.
- **Database Protection:** `.gitignore` and `.dockerignore` exclude `.env`, `.env.*`, `data/`, `*.db`, `*.sqlite*`, and `.workspace_secret`. SQLite files are never served as static files.
- **SQL Injection Defense:** 100% parameterized SQLite queries across `database/db_manager.py`.

---

## 4. Abuse & Cost Protection

Per-workspace and global sliding-window limits (`utils/rate_limiter.py`):
- AI Analysis: `15/hour`, `50/day` per workspace; `120/hour` global.
- Speech-to-Text: `15/hour` per workspace; `120/hour` global.
- Uploads: `30/hour` per workspace; `200/hour` global.

---

## 5. Remaining Limitations & Recommendations

1. Clearing browser cookies or switching devices starts a new empty anonymous workspace (no account recovery without login).
2. In-memory rate limits reset on container restart; use Redis for multi-instance deployments.
3. Because there is no login, anyone who gains physical/XSS access to a visitor's browser cookie can access that visitor's anonymous workspace until they click **Clear My Workspace**.
4. Do not store highly regulated data (HIPAA, PCI, classified material) in an anonymous zero-login public workspace.
