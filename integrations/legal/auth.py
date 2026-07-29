"""Minimal session auth for the legal appliance — a single shared password + an HMAC-signed cookie.

Stdlib only (no extra dependency); enough for a single-box on-prem pilot behind the customer's
network. Disabled when no password is configured (dev/demo stays open, mirroring the core's api_key
convention). Real per-user / AD-SSO auth is a later integration step.
"""
import base64
import hashlib
import hmac
import os
import time
from typing import Optional


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).decode().rstrip("=")


class Auth:
    COOKIE = "legal_session"

    def __init__(self, password: Optional[str], secret: Optional[str] = None, ttl_seconds: int = 12 * 3600):
        self.password = password or ""
        self.secret = (secret or os.getenv("LEGAL_SECRET") or "legal-appliance-secret").encode()
        self.ttl = ttl_seconds

    @property
    def enabled(self) -> bool:
        return bool(self.password)

    def check_password(self, pw: str) -> bool:
        return self.enabled and hmac.compare_digest(pw or "", self.password)

    def _sign(self, msg: str) -> str:
        return _b64(hmac.new(self.secret, msg.encode(), hashlib.sha256).digest())

    def issue(self, now: Optional[float] = None) -> str:
        exp = str(int((now if now is not None else time.time()) + self.ttl))
        return f"{exp}.{self._sign(exp)}"

    def valid(self, token: Optional[str], now: Optional[float] = None) -> bool:
        if not token or "." not in token:
            return False
        exp, sig = token.rsplit(".", 1)
        if not hmac.compare_digest(sig, self._sign(exp)):    # tampered / wrong secret
            return False
        try:
            return (now if now is not None else time.time()) < int(exp)   # not expired
        except ValueError:
            return False
