
"""Cryptographically secure anonymous workspace management for MeetMind AI.

Design goals:
- Public access with ZERO login, registration, email, username, or password gate.
- Each browser visitor automatically receives a unique private workspace backed by
  an HMAC-SHA256 signed opaque token stored in a browser cookie (``mm_ws_token``).
- The browser NEVER supplies a raw ``workspace_id``: the server validates the HMAC
  signature with ``hmac.compare_digest`` and derives ``workspace_id`` server-side.
- Tampering with cookies, query parameters, or IDs fails verification and cannot
  access any other visitor's workspace.
- Persists seamlessly across page refreshes and server restarts as long as the
  server secret (``MEETMIND_WORKSPACE_SECRET`` or ``data/.workspace_secret``) and
  the visitor's browser cookie are retained.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import logging
import os
from pathlib import Path
import secrets
import threading
from typing import Any

import streamlit as st

import config

logger = logging.getLogger(__name__)

DEFAULT_WORKSPACE_ID: str = "legacy_local"
WORKSPACE_COOKIE_NAME: str = "mm_ws_token"
_SESSION_TOKEN_KEY: str = "_mm_ws_token"
_SESSION_WS_ID_KEY: str = "_mm_workspace_id"
_SESSION_COOKIE_SYNCED_KEY: str = "_mm_ws_cookie_synced"
_COOKIE_MAX_AGE_SECONDS: int = 60 * 60 * 24 * 30  # 30 days
_TOKEN_VERSION: str = "v1"

_SECRET_LOCK = threading.Lock()
_CACHED_SECRET: bytes | None = None


def _b64u_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64u_decode(text: str) -> bytes | None:
    """Decode URL-safe Base64, rejecting invalid and non-canonical encodings."""
    try:
        if not isinstance(text, str) or not text:
            return None

        # Accept only URL-safe Base64 characters.
        if not all(c.isalnum() or c in "-_" for c in text):
            return None

        padded = text + "=" * (-len(text) % 4)
        decoded = base64.b64decode(
            padded.encode("ascii"),
            altchars=b"-_",
            validate=True,
        )

        # Reject non-canonical Base64 representations.
        canonical = (
            base64.urlsafe_b64encode(decoded)
            .decode("ascii")
            .rstrip("=")
        )

        if not hmac.compare_digest(text, canonical):
            return None

        return decoded

    except (ValueError, UnicodeError, TypeError):
        return None


def get_workspace_signing_secret(secret_path: Path | None = None) -> bytes:
    """Return the persistent server-side HMAC signing secret (never exposed to frontend)."""
    env_secret = os.getenv("MEETMIND_WORKSPACE_SECRET", "").strip()
    if env_secret:
        return hashlib.sha256(env_secret.encode("utf-8")).digest()

    target_path = Path(secret_path) if secret_path is not None else config.WORKSPACE_SECRET_PATH
    global _CACHED_SECRET

    with _SECRET_LOCK:
        if secret_path is None and _CACHED_SECRET is not None:
            return _CACHED_SECRET

        if target_path.is_file():
            try:
                raw_hex = target_path.read_text(encoding="utf-8").strip()
                raw = bytes.fromhex(raw_hex)

                if len(raw) >= 32:
                    if secret_path is None:
                        _CACHED_SECRET = raw
                    return raw

            except (OSError, ValueError) as exc:
                logger.warning(
                    "Could not read workspace secret file, regenerating: %s",
                    exc,
                )

        generated = secrets.token_bytes(32)

        try:
            target_path.parent.mkdir(parents=True, exist_ok=True)
            target_path.write_text(generated.hex(), encoding="utf-8")

            try:
                os.chmod(target_path, 0o600)
            except OSError:
                pass

        except OSError as exc:
            logger.warning(
                "Could not persist workspace secret to disk (using in-memory secret): %s",
                exc,
            )

        if secret_path is None:
            _CACHED_SECRET = generated

        return generated


def mint_workspace_token(secret: bytes | None = None) -> tuple[str, str]:
    """Generate a new signed opaque token and its server-derived workspace_id.

    Returns (token, workspace_id).
    """
    key = secret if secret is not None else get_workspace_signing_secret()
    nonce = secrets.token_bytes(24)
    sig = hmac.new(key, b"tok:" + nonce, hashlib.sha256).digest()

    token = f"{_TOKEN_VERSION}.{_b64u_encode(nonce)}.{_b64u_encode(sig)}"
    ws_id = derive_workspace_id_from_nonce(nonce, key)

    return token, ws_id


def derive_workspace_id_from_nonce(nonce: bytes, secret: bytes) -> str:
    """Derive a stable, opaque workspace identifier from a verified token nonce."""
    digest = hmac.new(secret, b"ws:" + nonce, hashlib.sha256).hexdigest()
    return f"ws_{digest[:24]}"


def verify_workspace_token(
    token: str | None,
    secret: bytes | None = None,
) -> str | None:
    """Verify an incoming signed token and return its server-derived workspace_id.

    Returns None if missing, malformed, wrong version, or signature invalid.
    """
    if not token or not isinstance(token, str):
        return None

    parts = token.strip().split(".")

    if len(parts) != 3 or parts[0] != _TOKEN_VERSION:
        return None

    nonce = _b64u_decode(parts[1])
    sig = _b64u_decode(parts[2])

    if nonce is None or sig is None or len(nonce) != 24 or len(sig) != 32:
        return None

    key = secret if secret is not None else get_workspace_signing_secret()
    expected = hmac.new(key, b"tok:" + nonce, hashlib.sha256).digest()

    if not hmac.compare_digest(sig, expected):
        return None

    return derive_workspace_id_from_nonce(nonce, key)


def _read_cookie_token() -> str | None:
    """Safely read mm_ws_token from st.context.cookies when available."""
    try:
        cookies = getattr(st.context, "cookies", None)

        if cookies and WORKSPACE_COOKIE_NAME in cookies:
            val = cookies.get(WORKSPACE_COOKIE_NAME)
            return str(val) if val else None

    except Exception:
        return None

    return None


def _persist_cookie_via_component(token: str) -> None:
    """Write the signed opaque workspace cookie in the visitor's browser."""
    try:
        if not (hasattr(st, "components") and hasattr(st.components, "v2")):
            return

        safe_token = (
            token.replace('"', "")
            .replace(";", "")
            .replace("\n", "")
            .replace("\r", "")
        )

        cookie_setter = st.components.v2.component(
            name="meetmind_ws_cookie_sync",
            html='<div class="mm-ws-sync" style="display:none;height:0;overflow:hidden;"></div>',
            css=".mm-ws-sync { display: none; height: 0; margin: 0; padding: 0; }",
            js="""
            export default function(component) {
              const data = component && component.data;
              if (!data || !data.token || !data.name) return;

              const secure = window.location.protocol === "https:" ? "; Secure" : "";

              document.cookie =
                data.name + "=" + encodeURIComponent(data.token) +
                "; Path=/; Max-Age=" + (data.max_age || 2592000) +
                "; SameSite=Lax" + secure;
            }
            """,
            isolate_styles=True,
        )

        cookie_setter(
            data={
                "name": WORKSPACE_COOKIE_NAME,
                "token": safe_token,
                "max_age": _COOKIE_MAX_AGE_SECONDS,
            },
            height=0,
            key="mm_ws_cookie_bridge",
        )

    except Exception as exc:
        logger.debug("Browser cookie persistence skipped: %s", exc)


def ensure_workspace_session(
    persist_cookie: bool = True,
) -> dict[str, Any]:
    """Ensure the current Streamlit visitor has a verified private anonymous workspace.

    - Never shows a login/password prompt.
    - Never trusts query-parameter workspace IDs.
    - Reads and verifies mm_ws_token cookie if present.
    - Mints a fresh signed token otherwise.
    """
    if config.USE_LEGACY_LOCAL_WORKSPACE:
        st.session_state[_SESSION_WS_ID_KEY] = DEFAULT_WORKSPACE_ID

        return {
            "workspace_id": DEFAULT_WORKSPACE_ID,
            "workspace_label": "Local Archive",
            "is_new": False,
            "is_legacy": True,
        }

    # 1. Reuse an already verified token in this live Streamlit session.
    existing_token = st.session_state.get(_SESSION_TOKEN_KEY)
    verified_ws = verify_workspace_token(existing_token)

    if verified_ws:
        if persist_cookie and not st.session_state.get(_SESSION_COOKIE_SYNCED_KEY):
            _persist_cookie_via_component(existing_token)
            st.session_state[_SESSION_COOKIE_SYNCED_KEY] = True

        st.session_state[_SESSION_WS_ID_KEY] = verified_ws

        return {
            "workspace_id": verified_ws,
            "workspace_label": verified_ws[-6:].upper(),
            "is_new": False,
            "is_legacy": False,
        }

    # 2. Resume visitor's existing private workspace from signed cookie.
    cookie_token = _read_cookie_token()
    cookie_ws = verify_workspace_token(cookie_token)

    if cookie_ws and cookie_token:
        st.session_state[_SESSION_TOKEN_KEY] = cookie_token
        st.session_state[_SESSION_WS_ID_KEY] = cookie_ws
        st.session_state[_SESSION_COOKIE_SYNCED_KEY] = True

        return {
            "workspace_id": cookie_ws,
            "workspace_label": cookie_ws[-6:].upper(),
            "is_new": False,
            "is_legacy": False,
        }

    # 3. Mint a brand-new isolated anonymous workspace.
    new_token, new_ws_id = mint_workspace_token()

    st.session_state[_SESSION_TOKEN_KEY] = new_token
    st.session_state[_SESSION_WS_ID_KEY] = new_ws_id
    st.session_state[_SESSION_COOKIE_SYNCED_KEY] = False

    if persist_cookie:
        _persist_cookie_via_component(new_token)
        st.session_state[_SESSION_COOKIE_SYNCED_KEY] = True

    logger.info(
        "Provisioned new anonymous private workspace (%s)",
        new_ws_id[-6:],
    )

    return {
        "workspace_id": new_ws_id,
        "workspace_label": new_ws_id[-6:].upper(),
        "is_new": True,
        "is_legacy": False,
    }


def get_current_workspace_id() -> str:
    """Return the server-verified active workspace_id for the current visitor."""
    if config.USE_LEGACY_LOCAL_WORKSPACE:
        return DEFAULT_WORKSPACE_ID

    cached_ws = st.session_state.get(_SESSION_WS_ID_KEY)
    token = st.session_state.get(_SESSION_TOKEN_KEY)
    verified = verify_workspace_token(token)

    if verified and verified != DEFAULT_WORKSPACE_ID and verified == cached_ws:
        return verified

    resolved = str(
        ensure_workspace_session(persist_cookie=False)["workspace_id"]
    )

    if (
        not config.USE_LEGACY_LOCAL_WORKSPACE
        and resolved == DEFAULT_WORKSPACE_ID
    ):
        # Defense-in-depth: never expose legacy_local to anonymous public visitors.
        new_token, new_ws_id = mint_workspace_token()
        st.session_state[_SESSION_TOKEN_KEY] = new_token
        st.session_state[_SESSION_WS_ID_KEY] = new_ws_id
        return new_ws_id

    return resolved
