"""Shared runner: one call to the model, then deterministic checks, then the envelope."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Callable

from pydantic import BaseModel, Field

from ..llm import LLM
from ..schemas import Document, Provenance, ResultStatus, TaskRequest, TaskResult


class Evidence(BaseModel):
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


@dataclass(frozen=True)
class TaskSpec:
    name: str
    prompt_version: str          # bump on every prompt or schema change; stored with each result
    system: str
    output_model: type[BaseModel]
    instruction: Callable[[TaskRequest], str]
    # Returns review reasons found by deterministic checks on the parsed output.
    checks: Callable[[BaseModel, TaskRequest], list[str]]


def run_task(spec: TaskSpec, req: TaskRequest, llm: LLM, model_requested: str) -> TaskResult:
    res = llm.generate(system=spec.system, documents=req.documents, instruction=spec.instruction(req), output_model=spec.output_model)
    prov = Provenance(
        task=spec.name,
        prompt_version=spec.prompt_version,
        model_requested=model_requested,
        model_served=res.model_served,
        input_sha256=input_sha256(req),
        anthropic_request_id=res.request_id,
        input_tokens=res.input_tokens,
        output_tokens=res.output_tokens,
    )
    common = dict(request_id=req.context.request_id, tenant_id=req.context.tenant_id, provenance=prov)

    if res.stop_reason == "refusal":
        return TaskResult(status=ResultStatus.declined, review_reasons=["model_declined"], error={"code": "declined", "category": res.refusal_category}, **common)
    if res.parsed is None:
        return TaskResult(status=ResultStatus.failed, review_reasons=["no_output"], error={"code": res.error or "unknown"}, **common)

    reasons = spec.checks(res.parsed, req)
    if res.model_served and res.model_served != model_requested:
        reasons.append("served_by_fallback_model")
    status = ResultStatus.needs_review if reasons else ResultStatus.completed
    return TaskResult(status=status, review_reasons=reasons, output=res.parsed.model_dump(), **common)
