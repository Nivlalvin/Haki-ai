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


# provider -> (base URL, env var holding the API key, default model)
# Defaults are starting points: check each provider's current model list.
PROVIDERS: dict[str, tuple[str | None, str | None, str]] = {
    "anthropic": (None, "ANTHROPIC_API_KEY", "claude-opus-5-5"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "llama-3.3-70b-versatile"),
    "mistral": ("https://api.mistral.ai/v1", "MISTRAL_API_KEY", "mistral-small-latest"),
    "ollama": ("http://localhost:11434/v1", None, "mistral-small"),
}


@dataclass(frozen=True)
class Settings:
    provider: str = field(default_factory=lambda: os.environ.get("HAKIFLOW_AI_PROVIDER", "anthropic").lower())
    # Empty -> the provider's default model.
    model: str = field(default_factory=lambda: os.environ.get("HAKIFLOW_AI_MODEL", ""))
    # Empty -> the provider's default URL. Set it to reach Ollama on another machine.
    base_url: str = field(default_factory=lambda: os.environ.get("HAKIFLOW_AI_BASE_URL", ""))
    effort: str = field(default_factory=lambda: os.environ.get("HAKIFLOW_AI_EFFORT", "medium"))
    signing_keys: dict[str, bytes] = field(default_factory=_keys_from_env)
    # Requests older or newer than this (seconds) are rejected; nonces are kept this long.
    clock_skew_seconds: int = field(default_factory=lambda: int(os.environ.get("HAKIFLOW_AI_CLOCK_SKEW", "300")))
    # Hard ceiling on source text per request (characters). Larger documents must be
    # split by the caller; this service never silently truncates.
    max_input_chars: int = field(default_factory=lambda: int(os.environ.get("HAKIFLOW_AI_MAX_INPUT_CHARS", "400000")))
    max_body_bytes: int = field(default_factory=lambda: int(os.environ.get("HAKIFLOW_AI_MAX_BODY_BYTES", "2000000")))

    def __post_init__(self) -> None:
        if self.provider not in PROVIDERS:
            raise ValueError(f"HAKIFLOW_AI_PROVIDER must be one of {sorted(PROVIDERS)}, got {self.provider!r}")
        default_url, _, default_model = PROVIDERS[self.provider]
        if not self.model:
            object.__setattr__(self, "model", default_model)
        if not self.base_url and default_url:
            object.__setattr__(self, "base_url", default_url)

    @property
    def api_key(self) -> str | None:
        env = PROVIDERS[self.provider][1]
        return os.environ.get(env) if env else None
