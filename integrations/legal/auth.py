"""Session auth with USERS + ROLES for the legal appliance.

A small user registry {username: (password, role)} + an HMAC-signed cookie carrying the username and
role (stdlib only, no dependency). Roles gate write actions: WRITE_ROLES may upload/analyze/draft;
everyone signed-in may search/view. Disabled when no users are configured (dev/demo stays open) —
but `require_access_control` makes the PRODUCTION entry point refuse that state unless it was asked
for by name, because "no users configured" is what everything shipped in deploy/legal/ used to
default to. Backward compatible: a single shared password maps to one user 'user', role 'lawyer'.

Real directory/AD-SSO integration is a later step; this covers the on-prem pilot.
"""
import base64
import hashlib
import hmac
import os
import secrets
import sys
import time
from typing import Dict, Optional, Tuple

WRITE_ROLES = {"lawyer", "admin"}      # may upload/analyze/draft; others are read-only (search/view)

SECRET_ENV = "LEGAL_SECRET"
ANONYMOUS_ENV = "LEGAL_ALLOW_ANONYMOUS"
_TRUTHY = {"1", "true", "yes", "on", "да"}


def _loud(*lines: str) -> None:
    """stderr, unbuffered, framed. This is what an operator sees in `docker logs`; a quiet log line
    about access control is indistinguishable from no log line at all."""
    print("\n".join(["", "=" * 78, *lines, "=" * 78, ""]), file=sys.stderr, flush=True)


def resolve_secret(secret: Optional[str] = None, announce: bool = False) -> bytes:
    """The HMAC key for session cookies.

    There is deliberately NO constant fallback. The previous default —
    `secret or os.getenv("LEGAL_SECRET") or "<a string in this file>"` — meant that on every
    appliance whose operator had not set LEGAL_SECRET (which is every appliance following the
    shipped .env.example) anyone who could read this public repository could mint a valid
    `admin` cookie and read the archive. A password was never involved.

    Unset now means a random per-process key. Chosen over refusing to start because the failure
    modes are not symmetric: a random key logs everyone out on restart, which is annoying and
    self-explanatory once announced; a hard refusal on a box whose operator only wanted the thing
    to boot invites them to delete LEGAL_USERS instead, trading a survivable annoyance for the
    exact catastrophe this function exists to prevent. Randomness also fails CLOSED — an old or
    foreign cookie simply stops verifying.
    """
    value = (secret if secret is not None else os.getenv(SECRET_ENV, "")) or ""
    value = value.strip()
    if value:
        return value.encode()
    if announce:
        _loud(f"[legal] {SECRET_ENV} is not set: session cookies are signed with a RANDOM key",
              "         generated for this process only. Everyone will be signed out on every",
              f"         restart. Set {SECRET_ENV} (e.g. `openssl rand -hex 32`) in",
              "         deploy/legal/.env to keep sessions across restarts.")
    return secrets.token_bytes(32)


def require_access_control(users: Optional[Dict[str, Tuple[str, str]]] = None,
                           password: Optional[str] = None,
                           allow_anonymous: Optional[str] = None) -> str:
    """Refuse to serve a confidential archive with no login unless that was chosen on purpose.

    Called by `webapp_entry` BEFORE the model loads. `create_legal_app` itself stays open when no
    users are configured — the seeded demo and the whole test suite depend on that, and a library
    that cannot be constructed without credentials is a library nobody uses correctly. The gate
    belongs at the deployment boundary, which is exactly where it was missing.

    The escape hatch is an env var an operator has to type by name, so an air-gapped single-user
    pilot can still run without a login; it is loud in the log every boot so it cannot quietly
    become the configuration of a ten-lawyer rollout.
    """
    if users or password:
        return "authenticated"
    raw = os.getenv(ANONYMOUS_ENV, "") if allow_anonymous is None else allow_anonymous
    if str(raw or "").strip().lower() in _TRUTHY:
        _loud(f"[legal] {ANONYMOUS_ENV} is set: the appliance is serving the document archive",
              "         WITHOUT a login. Anyone who can reach this port can read and export every",
              "         document in it. This is only defensible for a single-user, air-gapped",
              "         pilot. Set LEGAL_USERS to turn it off.")
        return "anonymous"
    raise RuntimeError(
        "\n".join((
            "отказ запуска: не настроен вход в приложение.",
            "",
            "Архив договоров — коммерческая тайна, а приложение слушает 0.0.0.0:8000. Без",
            "учётных записей его читает и выгружает любой, кто дотянется до порта.",
            "",
            "Задайте в deploy/legal/.env одно из двух:",
            "  LEGAL_USERS=ivanov:пароль:lawyer,petrova:пароль:viewer   (роли: lawyer|admin —",
            "                                                           полный доступ, viewer —",
            "                                                           только поиск и просмотр)",
            "  LEGAL_PASSWORD=общий-пароль                              (один пользователь)",
            "",
            "Пилот на одного человека в изолированном контуре может осознанно отключить вход:",
            f"  {ANONYMOUS_ENV}=1",
            "Это пишется в журнал при каждом запуске.",
        )))


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).decode().rstrip("=")


def parse_users(spec: Optional[str]) -> Dict[str, Tuple[str, str]]:
    """'alice:pw:lawyer,bob:pw2:viewer' -> {alice:(pw,lawyer), bob:(pw2,viewer)}. Role defaults lawyer."""
    users: Dict[str, Tuple[str, str]] = {}
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        bits = part.split(":")
        if len(bits) >= 2 and bits[0] and bits[1]:
            users[bits[0]] = (bits[1], (bits[2] if len(bits) >= 3 and bits[2] else "lawyer"))
    return users


class Auth:
    COOKIE = "legal_session"

    def __init__(self, users: Optional[Dict[str, Tuple[str, str]]] = None,
                 secret: Optional[str] = None, ttl_seconds: int = 12 * 3600):
        self.users = dict(users or {})
        # Announce a missing secret only when there are users to protect: with auth off the cookie
        # gates nothing, and a warning that fires on every demo boot is one nobody reads.
        self.secret = resolve_secret(secret, announce=bool(self.users))
        self.ttl = ttl_seconds

    @property
    def enabled(self) -> bool:
        return bool(self.users)

    def check(self, username: str, password: str) -> Optional[str]:
        """Return the user's role if credentials match, else None."""
        rec = self.users.get(username or "")
        if rec and hmac.compare_digest(password or "", rec[0]):
            return rec[1]
        return None

    def _sign(self, payload: str) -> str:
        return _b64(hmac.new(self.secret, payload.encode(), hashlib.sha256).digest())

    def issue(self, username: str, role: str, now: Optional[float] = None) -> str:
        exp = int((now if now is not None else time.time()) + self.ttl)
        payload = _b64(f"{exp}|{username}|{role}".encode())
        return f"{payload}.{self._sign(payload)}"

    def claims(self, token: Optional[str], now: Optional[float] = None) -> Optional[dict]:
        """Verified {'user','role'} from a cookie, or None if missing/tampered/expired."""
        if not token or "." not in token:
            return None
        payload, sig = token.rsplit(".", 1)
        if not hmac.compare_digest(sig, self._sign(payload)):
            return None
        try:
            exp, user, role = base64.urlsafe_b64decode(payload + "===").decode().split("|")
            if (now if now is not None else time.time()) >= int(exp):
                return None
            return {"user": user, "role": role}
        except Exception:
            return None
