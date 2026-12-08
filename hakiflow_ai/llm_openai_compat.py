"""Backend for providers that speak the OpenAI chat-completions format:
Groq, Mistral's API and Ollama (local).

Same contract as ClaudeLLM: untrusted documents go in tags, the output must
be JSON matching the task's Pydantic model, and anything else is a typed
failure. Smaller open models break format more often; the result is then
`failed` / `needs_review`, never silently accepted.

Uses only the standard library, so no extra dependency is needed.
"""

from __future__ import annotations

import json
import logging
import socket
import time
import urllib.error
import urllib.request

from pydantic import BaseModel, ValidationError

from .llm import UNTRUSTED_CONTENT_RULES, LLMResult, _failure, render_documents, strict_json_schema
from .schemas import Document

log = logging.getLogger("hakiflow_ai.llm")

RETRYABLE = {408, 409, 429, 500, 502, 503, 504}


class OpenAICompatibleLLM:
    def __init__(self, base_url: str, model: str, api_key: str | None, timeout: float = 10.0, max_retries: int = 1) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries

    def generate(self, *, system: str, documents: list[Document], instruction: str, output_model: type[BaseModel]) -> LLMResult:
        schema = json.dumps(strict_json_schema(output_model))
        payload = {
            "model": self.model,
            "temperature": 0,
            # JSON mode: the reply is a JSON object. The schema itself is in the
            # system prompt, and Pydantic validates the result afterwards.
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": (
                    f"{system}\n\n{UNTRUSTED_CONTENT_RULES}\n\n"
                    f"Reply with a single JSON object that matches this JSON schema exactly, and nothing else:\n{schema}"
                )},
                {"role": "user", "content": render_documents(documents) + "\n\n" + instruction},
            ],
        }
        status, body = self._post(payload)
        if status is None:
            return _failure(body.get("_error", "connection_error"))
        if status != 200:
            log.error("provider returned HTTP %s", status)
            return _failure("rate_limited" if status == 429 else f"api_error_{status}")

        choice = (body.get("choices") or [{}])[0]
        usage = body.get("usage") or {}
        base = dict(
            stop_reason=choice.get("finish_reason"),
            model_served=body.get("model", self.model),
            request_id=body.get("id"),
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
        )
        if choice.get("finish_reason") == "length":
            return LLMResult(parsed=None, error="output_truncated", **base)
        text = _strip_fences((choice.get("message") or {}).get("content") or "")
        try:
            parsed = output_model.model_validate(json.loads(text))
        except (json.JSONDecodeError, ValidationError) as e:
            log.warning("output failed validation: %s", type(e).__name__)
            return LLMResult(parsed=None, error="invalid_output", **base)
        return LLMResult(parsed=parsed, **base)

    def _post(self, payload: dict) -> tuple[int | None, dict]:
        data = json.dumps(payload).encode()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(self.url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return resp.status, json.loads(resp.read())
            except urllib.error.HTTPError as e:
                if e.code not in RETRYABLE or attempt == self.max_retries:
                    return e.code, {}
                delay = float(e.headers.get("retry-after") or 2 ** attempt)
            except (TimeoutError, socket.timeout):
                return None, {"_error": "timeout"}  # do not retry: the breaker and manual triage take over
            except urllib.error.URLError as e:
                if isinstance(e.reason, (TimeoutError, socket.timeout)):
                    return None, {"_error": "timeout"}
                if attempt == self.max_retries:
                    return None, {}
                delay = 2 ** attempt
            except json.JSONDecodeError:
                return None, {}
            time.sleep(min(delay, 5))
        return None, {}


def _strip_fences(text: str) -> str:
    """Open models often wrap JSON in ```json fences despite JSON mode. Strip them; nothing else is tolerated."""
    t = text.strip()
    if t.startswith("```") and t.endswith("```"):
        t = t[3:-3].strip()
        if t[:4].lower() == "json":
            t = t[4:]
    return t.strip()
