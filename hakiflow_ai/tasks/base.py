"""Shared runner: redact, one call to the model, re-hydrate, deterministic checks, envelope."""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass
from typing import Any, Callable

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..breaker import UNAVAILABLE
from ..llm import LLM
from ..redaction import Redactor
from ..schemas import Document, Provenance, ResultStatus, TaskRequest, TaskResult


class StrictModel(BaseModel):
    """Every model output type rejects fields it does not declare, so injected text
    cannot smuggle extra keys (e.g. "close_case": true) into downstream systems."""

    model_config = ConfigDict(extra="forbid")


class Evidence(StrictModel):
    document_id: str
    quote: str = Field(description="Exact, verbatim text copied from the document, 5-40 words")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().casefold()


def ungrounded_quotes(evidence: list[Evidence], documents: list[Document]) -> list[Evidence]:
    """Quotes that do not appear in the document they cite. A non-empty list means the model invented or misattributed text."""
    by_id = {d.document_id: _norm(d.text) for d in documents}
    return [e for e in evidence if _norm(e.quote) not in by_id.get(e.document_id, "")]


def input_sha256(req: TaskRequest) -> str:
    return hashlib.sha256(req.model_dump_json().encode()).hexdigest()


def output_sha256(output: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(output, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class TaskSpec:
    name: str
    prompt_version: str          # bump on every prompt or schema change; stored with each result
    system: str
    output_model: type[BaseModel]
    instruction: Callable[[TaskRequest], str]
    # Returns review reasons found by deterministic checks on the parsed output.
    checks: Callable[[BaseModel, TaskRequest], list[str]]
    # Optional: adjust the re-hydrated output using what redaction found (detect_pii adds those spans).
    after_redaction: Callable[[dict[str, Any], Redactor, list[Document]], dict[str, Any]] | None = None


def run_task(spec: TaskSpec, req: TaskRequest, llm: LLM, model_requested: str, *, redact: bool = False, presidio: Any = None) -> TaskResult:
    started = time.monotonic()
    redactor = Redactor()
    docs = req.documents
    if redact:
        docs = [
            Document(document_id=d.document_id, title=redactor.redact(d.title, req.redaction_terms, presidio), text=redactor.redact(d.text, req.redaction_terms, presidio))
            for d in req.documents
        ]

    res = llm.generate(system=spec.system, documents=docs, instruction=spec.instruction(req), output_model=spec.output_model)

    prov = Provenance(
        task=spec.name,
        prompt_version=spec.prompt_version,
        model_requested=model_requested,
        model_served=res.model_served,
        input_sha256=input_sha256(req),
        anthropic_request_id=res.request_id,
        input_tokens=res.input_tokens,
        output_tokens=res.output_tokens,
        redaction_applied=redact,
        redacted_values=redactor.count,
    )
    common = dict(request_id=req.context.request_id, tenant_id=req.context.tenant_id, provenance=prov)

    def finish(**kw: Any) -> TaskResult:
        prov.latency_ms = int((time.monotonic() - started) * 1000)
        return TaskResult(**common, **kw)

    if res.stop_reason == "refusal":
        return finish(status=ResultStatus.declined, review_reasons=["model_declined"], error={"code": "declined", "category": res.refusal_category})
    if res.parsed is None:
        code = res.error or "unknown"
        if code in UNAVAILABLE:
            return finish(status=ResultStatus.failed, review_reasons=["ai_unavailable"], error={"code": code}, fallback="manual_triage")
        return finish(status=ResultStatus.failed, review_reasons=["no_output"], error={"code": code})

    # Put real values back locally, then check against the ORIGINAL documents.
    output = redactor.rehydrate(res.parsed.model_dump())
    if spec.after_redaction and redact:
        output = spec.after_redaction(output, redactor, req.documents)
    try:
        parsed = spec.output_model.model_validate(output)
    except ValidationError:
        return finish(status=ResultStatus.failed, review_reasons=["no_output"], error={"code": "invalid_output"})

    reasons = spec.checks(parsed, req)
    if res.fallback_used:
        reasons.append("served_by_fallback_model")
    output = parsed.model_dump()
    prov.output_sha256 = output_sha256(output)
    status = ResultStatus.needs_review if reasons else ResultStatus.completed
    return finish(status=status, review_reasons=reasons, output=output)
