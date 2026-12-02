"""Settings, read once from the environment."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _keys_from_env() -> dict[str, bytes]:
    """HAKIFLOW_AI_SIGNING_KEYS="k1:secret1,k2:secret2" -> {"k1": b"secret1", ...}.

    Several keys at once let the API rotate its signing key without downtime.
    """
    raw = os.environ.get("HAKIFLOW_AI_SIGNING_KEYS", "")
    keys: dict[str, bytes] = {}
    for pair in filter(None, (p.strip() for p in raw.split(","))):
        key_id, _, secret = pair.partition(":")
        if not key_id or len(secret) < 32:
            raise ValueError(f"signing key {key_id!r} missing or shorter than 32 characters")
        keys[key_id] = secret.encode()
    return keys


@dataclass(frozen=True)
class Settings:
    model: str = field(default_factory=lambda: os.environ.get("HAKIFLOW_AI_MODEL", "claude-opus-5-5"))
    effort: str = field(default_factory=lambda: os.environ.get("HAKIFLOW_AI_EFFORT", "medium"))
    signing_keys: dict[str, bytes] = field(default_factory=_keys_from_env)
    # Requests older or newer than this (seconds) are rejected; nonces are kept this long.
    clock_skew_seconds: int = field(default_factory=lambda: int(os.environ.get("HAKIFLOW_AI_CLOCK_SKEW", "300")))
    # Hard ceiling on source text per request (characters). Larger documents must be
    # split by the caller; this service never silently truncates.
    max_input_chars: int = field(default_factory=lambda: int(os.environ.get("HAKIFLOW_AI_MAX_INPUT_CHARS", "400000")))
    max_body_bytes: int = field(default_factory=lambda: int(os.environ.get("HAKIFLOW_AI_MAX_BODY_BYTES", "2000000")))
