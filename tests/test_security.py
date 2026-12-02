import time

from conftest import KEY_ID, make_body, post, signed_headers

GOOD_CLASSIFICATION = {
    "category": "bribery", "secondary_categories": [], "suggested_priority": "high",
    "urgency_signals": [], "possible_protected_disclosure": False,
    "embedded_instructions_detected": False, "confidence": "high", "rationale": "r",
}


def test_valid_signature_accepted(client, llm):
    llm.next = GOOD_CLASSIFICATION
    assert post(client, "classify", make_body()).status_code == 200


def test_missing_headers_rejected(client):
    r = client.post("/v1/tasks/classify", content=make_body())
    assert r.status_code == 401 and r.json() == {"error": "unauthorized"}


def test_wrong_secret_rejected(client):
    assert post(client, "classify", make_body(), secret=b"y" * 40).status_code == 401


def test_unknown_key_id_rejected(client):
    assert post(client, "classify", make_body(), key_id="other").status_code == 401


def test_tampered_body_rejected(client):
    body = make_body()
    headers = signed_headers("/v1/tasks/classify", body)
    tampered = body.replace(b"inst-eacc", b"inst-other")  # tenant swap
    assert client.post("/v1/tasks/classify", content=tampered, headers=headers).status_code == 401


def test_signature_bound_to_path(client, llm):
    # A signature for one task cannot be replayed against another.
    body = make_body()
    headers = signed_headers("/v1/tasks/classify", body)
    assert client.post("/v1/tasks/summarize", content=body, headers=headers).status_code == 401


def test_stale_timestamp_rejected(client):
    assert post(client, "classify", make_body(), ts=int(time.time()) - 3600).status_code == 401


def test_replay_rejected(client, llm):
    llm.next = GOOD_CLASSIFICATION
    body = make_body()
    headers = signed_headers("/v1/tasks/classify", body, nonce="n" * 32)
    assert client.post("/v1/tasks/classify", content=body, headers=headers).status_code == 200
    assert client.post("/v1/tasks/classify", content=body, headers=headers).status_code == 401
    assert len(llm.calls) == 1  # model never called for the replay


def test_unsigned_request_never_reaches_model(client, llm):
    client.post("/v1/tasks/classify", content=make_body())
    assert llm.calls == []


def test_refuses_to_start_without_keys(llm):
    import pytest
    from hakiflow_ai.app import create_app
    from hakiflow_ai.config import Settings
    with pytest.raises(RuntimeError):
        create_app(Settings(signing_keys={}), llm)


def test_short_key_rejected_at_config(monkeypatch):
    import pytest
    from hakiflow_ai.config import Settings
    monkeypatch.setenv("HAKIFLOW_AI_SIGNING_KEYS", f"{KEY_ID}:short")
    with pytest.raises(ValueError):
        Settings()
