"""Who is calling, as the gateway vouches for it.

FoodScholar has no authentication of its own. Until now every route took
`user_id`, `member_id`, `user_sub` and `is_admin` from the request body or the
query string and believed them, so anything that could reach port 8001 could
read anyone's questions, act as any member, or call the admin routes.

Only the gateway can say who a caller is: it verifies the Keycloak token and
checks that the caller may act as the member they name. So the gateway signs
that answer and FoodScholar verifies the signature:

    X-WiseFood-Identity: v1.<payload_b64>.<sig_hex>

- payload: compact JSON (``json.dumps(obj, separators=(",", ":"),
  sort_keys=True)``), UTF-8, base64url without padding::

      {"aud": "foodscholar", "exp": <unix seconds>,
       "member": "<member_id or null>", "roles": [<lowercased, sorted>],
       "sub": "<user sub>"}

- sig: hex HMAC-SHA256(FOODSCHOLAR_ASSERTION_SECRET, "v1." + payload_b64)

**Enabling it is setting the secret** (``FOODSCHOLAR_ASSERTION_SECRET``), on
the gateway and here. With it set, identity and roles come only from a valid
assertion: a body or query `user_id`/`member_id` that differs is refused with
403, member-scoped and admin routes need an assertion, and a request without
one is anonymous (public routes only). Without the secret the service logs a
warning at startup and behaves as before, so FoodScholar can be deployed
before the gateway signs anything.

Replay is bounded by the expiry (at most ten minutes ahead), as in FoodChat's
member assertion: the assertion carries no authority beyond "this caller, for
the next few minutes", and the gateway has already authenticated them.

`sign()` lives here so both sides sign the same bytes: the gateway can copy
this function verbatim, and the tests build real assertions with it.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import logging
import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Tuple

logger = logging.getLogger(__name__)

HEADER = "X-WiseFood-Identity"
VERSION = "v1"
AUDIENCE = "foodscholar"

#: Tolerated clock skew between the gateway and this pod.
CLOCK_SKEW_SECONDS = 30
#: How far ahead an expiry may lie. A longer-lived assertion is refused rather
#: than trusted: a captured header must be worth little.
MAX_LIFETIME_SECONDS = 600
#: What the gateway is expected to mint (it may choose less).
DEFAULT_TTL_SECONDS = 300

#: Upper bound on the header we are willing to parse at all.
_MAX_HEADER_CHARS = 4096


class AssertionInvalid(Exception):
    """The assertion was malformed, forged, expired or not for us."""


@dataclass(frozen=True)
class Identity:
    """The caller, as the gateway vouched for them."""

    sub: str
    member: Optional[str] = None
    roles: Tuple[str, ...] = field(default_factory=tuple)
    exp: int = 0

    @property
    def is_admin(self) -> bool:
        return "admin" in self.roles

    def has_any_role(self, roles: Iterable[str]) -> bool:
        wanted = {r.strip().lower() for r in roles if r and r.strip()}
        return bool(wanted & set(self.roles))


# The verified identity for the current request. A ContextVar, set by the
# middleware, so a handler that forgets to ask still cannot be handed someone
# else's identity, and background tasks spawned by the request inherit it.
_IDENTITY: ContextVar[Optional[Identity]] = ContextVar("fs_identity", default=None)


# ------------------------------------------------------------------ config --

def secret() -> Optional[str]:
    """The shared signing key, or None when assertions are not configured."""
    from config import config

    value = str(config.settings.get("FOODSCHOLAR_ASSERTION_SECRET") or "").strip()
    return value or None


def enforcing() -> bool:
    """Whether identity comes only from a verified assertion."""
    return secret() is not None


# ------------------------------------------------------------------ format --

def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64url_decode(text: str) -> bytes:
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode((text + padding).encode("ascii"))


def _signature(payload_b64: str, key: str) -> str:
    message = f"{VERSION}.{payload_b64}".encode("utf-8")
    return hmac.new(key.encode("utf-8"), message, hashlib.sha256).hexdigest()


def encode_payload(payload: dict) -> str:
    """The canonical payload encoding both sides must produce."""
    compact = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    return _b64url_encode(compact.encode("utf-8"))


def sign(
    sub: str,
    member: Optional[str] = None,
    roles: Iterable[str] = (),
    *,
    key: Optional[str] = None,
    ttl: int = DEFAULT_TTL_SECONDS,
    now: Optional[float] = None,
) -> str:
    """Mint an assertion. FoodScholar never calls this in production.

    Here so the format has exactly one definition (the gateway can copy it)
    and so tests can prove a forged or edited assertion is refused.
    """
    signing_key = key or secret()
    if not signing_key:
        raise ValueError("No assertion secret configured")
    issued = now if now is not None else time.time()
    payload = {
        "aud": AUDIENCE,
        "exp": int(issued + ttl),
        "member": member or None,
        "roles": sorted({str(r).strip().lower() for r in roles if str(r).strip()}),
        "sub": sub,
    }
    payload_b64 = encode_payload(payload)
    return f"{VERSION}.{payload_b64}.{_signature(payload_b64, signing_key)}"


def verify(
    header_value: Optional[str],
    *,
    key: Optional[str] = None,
    now: Optional[float] = None,
) -> Identity:
    """The identity this assertion vouches for. Raises AssertionInvalid."""
    signing_key = key or secret()
    if not signing_key:
        raise AssertionInvalid("assertions are not configured")
    if not header_value:
        raise AssertionInvalid("missing assertion")
    value = header_value.strip()
    if len(value) > _MAX_HEADER_CHARS:
        raise AssertionInvalid("assertion too long")

    parts = value.split(".")
    if len(parts) != 3:
        raise AssertionInvalid("malformed assertion")
    version, payload_b64, provided = parts
    if version != VERSION:
        raise AssertionInvalid("unsupported assertion version")
    if not payload_b64 or not provided:
        raise AssertionInvalid("malformed assertion")

    # Signature before anything in the payload is believed, and compared in
    # constant time: an edited payload and a forged one fail the same way.
    expected = _signature(payload_b64, signing_key)
    if not hmac.compare_digest(expected, provided.lower()):
        raise AssertionInvalid("bad signature")

    try:
        payload: Any = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except (ValueError, UnicodeDecodeError, binascii.Error):
        raise AssertionInvalid("unreadable payload") from None
    if not isinstance(payload, dict):
        raise AssertionInvalid("unreadable payload")

    if payload.get("aud") != AUDIENCE:
        raise AssertionInvalid("wrong audience")

    exp = payload.get("exp")
    if isinstance(exp, bool) or not isinstance(exp, int):
        raise AssertionInvalid("bad expiry")
    current = now if now is not None else time.time()
    if exp <= current - CLOCK_SKEW_SECONDS:
        raise AssertionInvalid("expired")
    if exp > current + MAX_LIFETIME_SECONDS:
        raise AssertionInvalid("expiry too far ahead")

    sub = payload.get("sub")
    if not isinstance(sub, str) or not sub.strip():
        raise AssertionInvalid("missing subject")
    member = payload.get("member")
    if member is not None and (not isinstance(member, str) or not member.strip()):
        raise AssertionInvalid("bad member")
    roles = payload.get("roles", [])
    if not isinstance(roles, list) or not all(isinstance(r, str) for r in roles):
        raise AssertionInvalid("bad roles")

    return Identity(
        sub=sub.strip(),
        member=member.strip() if isinstance(member, str) else None,
        roles=tuple(sorted({r.strip().lower() for r in roles if r.strip()})),
        exp=exp,
    )


# ----------------------------------------------------------------- request --

def current() -> Optional[Identity]:
    """The verified identity of this request, or None (anonymous / not enforcing)."""
    return _IDENTITY.get()


def set_current(identity: Optional[Identity]):
    """Bind an identity to this context; returns the reset token."""
    return _IDENTITY.set(identity)


def reset_current(token) -> None:
    _IDENTITY.reset(token)


class IdentityMiddleware:
    """Verify the gateway's assertion once per request.

    Pure ASGI, like obs_context's middleware: BaseHTTPMiddleware runs the app
    in a child task, which breaks ContextVars and interferes with the SSE
    streams this service serves.

    With the secret unset it does nothing. With it set, a missing header makes
    the request anonymous (the route policy then decides), and a header that
    fails verification is refused here with 401: a gateway signing with the
    wrong key should fail loudly, not quietly degrade every user to anonymous.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not enforcing():
            await self.app(scope, receive, send)
            return

        raw = None
        header_key = HEADER.lower().encode("latin-1")
        for key, value in scope.get("headers") or []:
            if key.lower() == header_key:
                raw = value.decode("latin-1")
                break

        identity: Optional[Identity] = None
        if raw is not None:
            try:
                identity = verify(raw)
            except AssertionInvalid as exc:
                # The reason is logged, never the header (it is a credential).
                logger.warning(
                    "identity.rejected", extra={"reason": str(exc), "path": scope.get("path")}
                )
                await _send_json(
                    send,
                    401,
                    {
                        "success": False,
                        "error": {
                            "title": "Unauthorized",
                            "detail": "Invalid identity assertion.",
                            "code": "auth/unauthorized",
                        },
                    },
                )
                return

        token = _IDENTITY.set(identity)
        try:
            if identity is not None:
                # Model-usage telemetry and logs are attributed to a verified
                # subject from here on (obs_context resets it per request).
                try:
                    import obs_context

                    obs_context.set_user_sub(identity.sub)
                except Exception:  # pragma: no cover - defensive
                    pass
            scope.setdefault("state", {})["identity"] = identity
            await self.app(scope, receive, send)
        finally:
            _IDENTITY.reset(token)


async def _send_json(send, status: int, body: dict) -> None:
    payload = json.dumps(body).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(payload)).encode("latin-1")),
            ],
        }
    )
    await send({"type": "http.response.body", "body": payload})


def log_startup_mode() -> None:
    """One line at boot saying whether identity is verified."""
    if enforcing():
        logger.info(
            "Identity assertions ENFORCED (FOODSCHOLAR_ASSERTION_SECRET is set): "
            "user, member and roles come only from the gateway's signed header."
        )
    else:
        logger.warning(
            "FOODSCHOLAR_ASSERTION_SECRET is not set: FoodScholar trusts the "
            "user_id, member_id and is_admin it is given in bodies and query "
            "strings. Anything that can reach this port can act as any user. "
            "Set the same secret here and on the gateway to close it."
        )
