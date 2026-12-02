from __future__ import annotations

import json
import secrets
import time

import pytest
from fastapi.testclient import TestClient

from hakiflow_ai.app import create_app
from hakiflow_ai.config import Settings
from hakiflow_ai.llm import LLMResult
from hakiflow_ai.security import sign

KEY_ID = "test-k1"
SECRET = b"x" * 40

COMPLAINT = (
    "I am a clerk at the Kisima County land registry. On 14 March 2026 the registrar "
    "asked me to backdate a title transfer for plot 2231 in exchange for KES 250,000. "
    "I refused and since then I have been threatened with transfer to a remote station. "
    "I fear for my job and my safety."
)


class FakeLLM:
    """Returns a canned output (or a canned failure) and records what it was sent."""

    def __init__(self) -> None:
        self.next: dict | None = None
        self.stop_reason = "end_turn"
        self.model_served = "claude-opus-5-5"
        self.error: str | None = None
        self.calls: list[dict] = []

    def generate(self, *, system, documents, instruction, output_model):
        self.calls.append({"system": system, "documents": documents, "instruction": instruction})
        base = dict(stop_reason=self.stop_reason, model_served=self.model_served, request_id="req_test", input_tokens=10, output_tokens=5)
        if self.stop_reason == "refusal":
            return LLMResult(parsed=None, refusal_category="general_harms", **base)
        if self.error:
            return LLMResult(parsed=None, error=self.error, **base)
        return LLMResult(parsed=output_model.model_validate(self.next), fallback_used=self.model_served != "claude-opus-5-5", **base)


@pytest.fixture
def llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def client(llm) -> TestClient:
    settings = Settings(model="claude-opus-5-5", signing_keys={KEY_ID: SECRET}, max_input_chars=5000)
    return TestClient(create_app(settings, llm))


def make_body(**overrides) -> bytes:
    body = {
        "context": {"request_id": "r-1", "tenant_id": "inst-eacc", "case_ref": "C-2026-0042", "actor_id": "u-17"},
        "documents": [{"document_id": "d1", "title": "Complaint", "text": COMPLAINT}],
        "taxonomy": ["bribery", "abuse_of_office", "land_fraud", "maladministration"],
    }
    body.update(overrides)
    return json.dumps(body).encode()


def signed_headers(path: str, body: bytes, *, nonce: str | None = None, ts: int | None = None, secret: bytes = SECRET, key_id: str = KEY_ID) -> dict:
    ts_s = str(int(time.time()) if ts is None else ts)
    nonce = nonce or secrets.token_hex(16)
    return {
        "content-type": "application/json",
        "x-hakiflow-key-id": key_id,
        "x-hakiflow-timestamp": ts_s,
        "x-hakiflow-nonce": nonce,
        "x-hakiflow-signature": sign(secret, key_id, ts_s, nonce, "POST", path, body),
    }


def post(client: TestClient, task: str, body: bytes, **sig_kwargs):
    path = f"/v1/tasks/{task}"
    return client.post(path, content=body, headers=signed_headers(path, body, **sig_kwargs))
