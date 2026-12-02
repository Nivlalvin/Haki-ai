"""Signed internal boundary between the HakiFlow API and the AI service.

The API signs every request; this service verifies it before reading the body.

Canonical string (UTF-8, newline separated):

    v1
    <key id>
    <unix timestamp, seconds>
    <nonce>
    <HTTP method, upper case>
    <path>
    <hex sha256 of the raw body>

Signature header = hex(HMAC-SHA256(secret[key id], canonical string)).

NOTE: the existing repository already has a signer/verifier on the Kotlin/TS
side. Before merging, align this format with that one (or vice versa) — do not
run two schemes.
"""

from __future__ import annotations

import hashlib
import hmac
import threading
import time
from dataclasses import dataclass
from typing import Protocol

HEADER_KEY_ID = "x-hakiflow-key-id"
HEADER_TIMESTAMP = "x-hakiflow-timestamp"
HEADER_NONCE = "x-hakiflow-nonce"
HEADER_SIGNATURE = "x-hakiflow-signature"


class SignatureError(Exception):
    """Raised for any verification failure. The message is safe to log, never to return."""


def canonical_string(key_id: str, timestamp: str, nonce: str, method: str, path: str, body: bytes) -> bytes:
    body_hash = hashlib.sha256(body).hexdigest()
    return "\n".join(["v1", key_id, timestamp, nonce, method.upper(), path, body_hash]).encode()


def sign(secret: bytes, key_id: str, timestamp: str, nonce: str, method: str, path: str, body: bytes) -> str:
    return hmac.new(secret, canonical_string(key_id, timestamp, nonce, method, path, body), hashlib.sha256).hexdigest()


class NonceStore(Protocol):
    def claim(self, key_id: str, nonce: str, ttl_seconds: int) -> bool:
        """Record the nonce; return False if it was already seen within the TTL."""


class InMemoryNonceStore:
    """Single-process store for development and tests only.

    Production must use a shared, persistent store (the platform already has
    persistent replay protection in PostgreSQL), e.g.:

        CREATE TABLE ai_request_nonce (
            key_id     text        NOT NULL,
            nonce      text        NOT NULL,
            expires_at timestamptz NOT NULL,
            PRIMARY KEY (key_id, nonce)
        );
        INSERT INTO ai_request_nonce VALUES (%s, %s, now() + %s * interval '1 second')
        ON CONFLICT DO NOTHING;   -- 0 rows inserted => replay
    """

    def __init__(self) -> None:
        self._seen: dict[tuple[str, str], float] = {}
        self._lock = threading.Lock()

    def claim(self, key_id: str, nonce: str, ttl_seconds: int) -> bool:
        now = time.monotonic()
        with self._lock:
            # Purge expired entries so memory stays bounded.
            for k in [k for k, exp in self._seen.items() if exp <= now]:
                del self._seen[k]
            if (key_id, nonce) in self._seen:
                return False
            self._seen[(key_id, nonce)] = now + ttl_seconds
            return True


@dataclass
class Verifier:
    keys: dict[str, bytes]
    nonces: NonceStore
    clock_skew_seconds: int = 300

    def verify(self, headers: dict[str, str], method: str, path: str, body: bytes, now: float | None = None) -> str:
        """Return the key id on success; raise SignatureError otherwise."""
        h = {k.lower(): v for k, v in headers.items()}
        key_id, ts, nonce, sig = (h.get(HEADER_KEY_ID), h.get(HEADER_TIMESTAMP), h.get(HEADER_NONCE), h.get(HEADER_SIGNATURE))
        if not all([key_id, ts, nonce, sig]):
            raise SignatureError("missing signature headers")
        secret = self.keys.get(key_id)
        if secret is None:
            raise SignatureError("unknown key id")
        if not (16 <= len(nonce) <= 128):
            raise SignatureError("bad nonce length")
        try:
            ts_int = int(ts)
        except ValueError:
            raise SignatureError("bad timestamp") from None
        now = time.time() if now is None else now
        if abs(now - ts_int) > self.clock_skew_seconds:
            raise SignatureError("timestamp outside allowed window")
        expected = sign(secret, key_id, ts, nonce, method, path, body)
        if not hmac.compare_digest(expected, sig):
            raise SignatureError("signature mismatch")
        # Claim the nonce only after the signature checks out, so unsigned junk
        # cannot fill the store. Keep it for twice the window: a request is
        # accepted for skew seconds either side of its timestamp.
        if not self.nonces.claim(key_id, nonce, 2 * self.clock_skew_seconds):
            raise SignatureError("replayed nonce")
        return key_id
