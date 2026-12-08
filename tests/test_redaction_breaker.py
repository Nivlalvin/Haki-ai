from hakiflow_ai.breaker import CircuitBreakerLLM
from hakiflow_ai.config import Settings
from hakiflow_ai.llm import LLMResult
from hakiflow_ai.redaction import Redactor


def test_kenyan_patterns():
    r = Redactor()
    out = r.redact("ID No. 23456789, national ID: 1234567, phone 0712345678, +254 712 345 678, 254110123456, KRA P051234567Q, a@b.co.ke")
    for raw in ["23456789", "1234567", "0712345678", "+254 712 345 678", "254110123456", "P051234567Q", "a@b.co.ke"]:
        assert raw not in out, raw
    assert out.count("[PHONE_") == 3 and "[ID_1]" in out and "[ID_2]" in out


def test_amounts_and_unlabelled_numbers_are_kept():
    r = Redactor()
    text = "Paid KES 25000000 on 12/03/2026, receipt 12345678, plot 2231."
    assert r.redact(text) == text


def test_same_value_same_placeholder():
    r = Redactor()
    out = r.redact("Call 0712345678. Again: 0712345678.")
    assert out == "Call [PHONE_1]. Again: [PHONE_1]."


def test_terms_and_name_parts_with_word_boundaries():
    r = Redactor()
    out = r.redact("Jane Wanjiku reported. Jane said so. Janet did not.", terms=["Jane Wanjiku"])
    assert "Wanjiku" not in out and "Jane said" not in out and "Janet did not" in out


def test_rehydrate_nested():
    r = Redactor()
    r.redact("Call 0712345678", terms=["Jane Wanjiku"])
    assert r.rehydrate({"a": ["[PHONE_1]"], "b": {"c": "x [PHONE_1] y"}, "n": 3}) == {"a": ["0712345678"], "b": {"c": "x 0712345678 y"}, "n": 3}


def test_redaction_defaults():
    assert Settings(provider="groq", signing_keys={}).redaction_enabled
    assert Settings(provider="anthropic", signing_keys={}).redaction_enabled
    assert not Settings(provider="ollama", signing_keys={}).redaction_enabled
    assert Settings(provider="ollama", redact="on", signing_keys={}).redaction_enabled
    assert Settings(provider="ollama", signing_keys={}).model == "qwen2.5:7b"


class Flaky:
    def __init__(self, errors):
        self.errors = list(errors)
        self.calls = 0

    def generate(self, **kw):
        self.calls += 1
        e = self.errors.pop(0) if self.errors else None
        return LLMResult(parsed=None, stop_reason=None, model_served=None, request_id=None, input_tokens=None, output_tokens=None, error=e)


def call(b):
    return b.generate(system="", documents=[], instruction="", output_model=None)


def test_breaker_opens_then_half_opens_then_closes():
    now = [0.0]
    inner = Flaky(["timeout", "rate_limited", "timeout", None])
    b = CircuitBreakerLLM(inner, threshold=3, cooldown=60, clock=lambda: now[0])
    for _ in range(3):
        call(b)
    assert b.state == "open"
    assert call(b).error == "circuit_open" and inner.calls == 3
    now[0] = 61
    assert b.state == "half_open"
    assert call(b).error is None and b.state == "closed"


def test_failed_trial_reopens():
    now = [0.0]
    b = CircuitBreakerLLM(Flaky(["timeout"] * 4), threshold=3, cooldown=60, clock=lambda: now[0])
    for _ in range(3):
        call(b)
    now[0] = 61
    call(b)  # trial fails
    assert b.state == "open"


def test_bad_answers_do_not_trip_the_breaker():
    b = CircuitBreakerLLM(Flaky(["invalid_output"] * 5), threshold=3, cooldown=60)
    for _ in range(5):
        call(b)
    assert b.state == "closed"
