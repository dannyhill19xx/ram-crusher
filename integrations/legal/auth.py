"""Session auth with USERS + ROLES for the legal appliance.

A small user registry {username: (password, role)} + an HMAC-signed cookie carrying the username and
role (stdlib only, no dependency). Roles gate write actions: WRITE_ROLES may upload/analyze/draft;
everyone signed-in may search/view. Disabled when no users are configured (dev/demo stays open).
Backward compatible: a single shared password maps to one user 'user' with role 'lawyer'.

Real directory/AD-SSO integration is a later step; this covers the on-prem pilot.
"""
import base64
import hashlib
import hmac
import os
import time
from typing import Dict, Optional, Tuple

WRITE_ROLES = {"lawyer", "admin"}      # may upload/analyze/draft; others are read-only (search/view)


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
        self.secret = (secret or os.getenv("LEGAL_SECRET") or "legal-appliance-secret").encode()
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
