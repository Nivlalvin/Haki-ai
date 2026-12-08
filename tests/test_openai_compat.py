"""Groq / Mistral / Ollama backend, tested against a fake local HTTP server."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from hakiflow_ai.config import Settings
from hakiflow_ai.llm import make_llm
from hakiflow_ai.llm_openai_compat import OpenAICompatibleLLM
from hakiflow_ai.schemas import Document
from hakiflow_ai.tasks.definitions import Classification

GOOD = {
    "category": "bribery", "secondary_categories": [], "suggested_priority": "high", "urgency_signals": [],
    "possible_protected_disclosure": False, "embedded_instructions_detected": False, "confidence": "high", "rationale": "r",
}


class FakeProvider:
    def __init__(self):
        self.replies: list[tuple[int, dict]] = []
        self.requests: list[dict] = []
        provider = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                provider.requests.append({"path": self.path, "auth": self.headers.get("Authorization"),
                                          "body": json.loads(self.rfile.read(int(self.headers["Content-Length"])))})
                status, body = provider.replies.pop(0)
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Retry-After", "0")
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"


def completion(content: str, finish="stop") -> dict:
    return {"id": "chatcmpl-1", "model": "llama-test", "choices": [{"message": {"content": content}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20}}


@pytest.fixture
def provider():
    p = FakeProvider()
    yield p
    p.server.shutdown()


def call(llm):
    return llm.generate(system="sys", documents=[Document(document_id="d1", text="hello")], instruction="go", output_model=Classification)


def test_valid_json_parsed(provider):
    provider.replies.append((200, completion(json.dumps(GOOD))))
    res = call(OpenAICompatibleLLM(provider.url, "llama-test", "gsk_test"))
    assert res.parsed.category == "bribery" and res.input_tokens == 100
    sent = provider.requests[0]
    assert sent["path"] == "/v1/chat/completions"
    assert sent["auth"] == "Bearer gsk_test"
    assert sent["body"]["response_format"] == {"type": "json_object"}
    assert "JSON schema" in sent["body"]["messages"][0]["content"]
    assert "<citizen_narrative" in sent["body"]["messages"][1]["content"]


def test_no_key_sends_no_auth_header(provider):  # Ollama
    provider.replies.append((200, completion(json.dumps(GOOD))))
    call(OpenAICompatibleLLM(provider.url, "mistral-small", None))
    assert provider.requests[0]["auth"] is None


def test_bad_json_is_failure_not_crash(provider):
    provider.replies.append((200, completion("Sure! Here is the classification: bribery")))
    assert call(OpenAICompatibleLLM(provider.url, "m", None)).error == "invalid_output"


def test_wrong_shape_is_failure(provider):
    provider.replies.append((200, completion(json.dumps({"category": "bribery"}))))
    assert call(OpenAICompatibleLLM(provider.url, "m", None)).error == "invalid_output"


def test_truncated_output(provider):
    provider.replies.append((200, completion('{"category": "bri', finish="length")))
    assert call(OpenAICompatibleLLM(provider.url, "m", None)).error == "output_truncated"


def test_rate_limit_retried_then_succeeds(provider):
    provider.replies += [(429, {}), (200, completion(json.dumps(GOOD)))]
    res = call(OpenAICompatibleLLM(provider.url, "m", None))
    assert res.parsed is not None and len(provider.requests) == 2


def test_auth_error_not_retried(provider):
    provider.replies.append((401, {}))
    assert call(OpenAICompatibleLLM(provider.url, "m", "bad")).error == "api_error_401"
    assert len(provider.requests) == 1


def test_unreachable_server():
    assert call(OpenAICompatibleLLM("http://127.0.0.1:9/v1", "m", None, max_retries=0)).error == "connection_error"


def test_provider_settings(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_x")
    s = Settings(provider="groq", signing_keys={})
    assert s.base_url == "https://api.groq.com/openai/v1" and s.model == "llama-3.3-70b-versatile" and s.api_key == "gsk_x"
    llm = make_llm(s)
    assert isinstance(llm.inner, OpenAICompatibleLLM) and llm.inner.timeout == 10.0  # wrapped in the circuit breaker
    o = Settings(provider="ollama", model="qwen2.5:14b", base_url="http://gpu-box:11434/v1", signing_keys={})
    assert o.model == "qwen2.5:14b" and o.base_url == "http://gpu-box:11434/v1"


def test_groq_without_key_refuses(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        make_llm(Settings(provider="groq", signing_keys={}))


def test_unknown_provider_rejected():
    with pytest.raises(ValueError):
        Settings(provider="gpt", signing_keys={})
