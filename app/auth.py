"""Enkel tilgangskontroll for intern test: én felles tilgangskode.

Riktig kode gir en signert, HttpOnly informasjonskapsel. Uten ACCESS_CODE i
miljøet er alt stengt (fail closed).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import time

from .config import settings

COOKIE_NAME = "sk_session"
COOKIE_MAX_AGE = 30 * 24 * 3600


def _sign(payload: str) -> str:
    mac = hmac.new(settings.session_secret, payload.encode("utf-8"), hashlib.sha256).digest()
    return base64.urlsafe_b64encode(mac).decode("ascii").rstrip("=")


def make_token() -> str:
    payload = f"{int(time.time()) + COOKIE_MAX_AGE}.{secrets.token_urlsafe(8)}"
    return f"{payload}.{_sign(payload)}"


def verify_token(token: str | None) -> bool:
    if not token or not settings.access_code:
        return False
    try:
        exp, nonce, sig = token.split(".")
        payload = f"{exp}.{nonce}"
        if not hmac.compare_digest(sig, _sign(payload)):
            return False
        return int(exp) > time.time()
    except (ValueError, TypeError):
        return False


def check_code(code: str) -> bool:
    if not settings.access_code:
        return False
    return hmac.compare_digest(
        hashlib.sha256(code.strip().encode("utf-8")).digest(),
        hashlib.sha256(settings.access_code.encode("utf-8")).digest(),
    )


class LoginLimiter:
    """Maks N feilforsøk per klient i et tidsvindu."""

    def __init__(self, max_attempts: int = 6, window_s: int = 300):
        self.max_attempts = max_attempts
        self.window_s = window_s
        self._fails: dict[str, list[float]] = {}

    def blocked(self, key: str) -> bool:
        now = time.time()
        fails = [t for t in self._fails.get(key, []) if now - t < self.window_s]
        self._fails[key] = fails
        return len(fails) >= self.max_attempts

    def fail(self, key: str) -> None:
        self._fails.setdefault(key, []).append(time.time())
        if len(self._fails) > 5000:  # ikke la tabellen vokse uten grense
            self._fails.clear()

    def ok(self, key: str) -> None:
        self._fails.pop(key, None)


limiter = LoginLimiter()
