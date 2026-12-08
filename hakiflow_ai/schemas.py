"""Wire contract between the HakiFlow API and the AI service.

Request: an envelope (who, which tenant, which case) plus task input.
Response: an envelope that always says the output is advisory, carries
everything needed to audit it later (model, prompt version, input hash), and
lists the reasons a human must look at it.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field

ID_PATTERN = r"^[A-Za-z0-9._:-]{1,128}$"


class Document(BaseModel):
    """One piece of source text. The API extracts text from files; this service never sees raw uploads."""

    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(pattern=ID_PATTERN)
    title: str = Field(default="", max_length=300)
    text: str = Field(min_length=1)


class RequestContext(BaseModel):
    """Who is asking and on whose behalf. Signed with the body, so it cannot be swapped."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(pattern=ID_PATTERN)
    tenant_id: str = Field(pattern=ID_PATTERN)
    case_ref: str | None = Field(default=None, pattern=ID_PATTERN)
    actor_id: str = Field(pattern=ID_PATTERN, description="User or system principal that triggered the request")
    # The API decides what the caller may see; it passes only documents the
    # actor is authorised to read. This service does no authorization of its own.


class TaskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    context: RequestContext
    documents: list[Document] = Field(min_length=1, max_length=50)
    # Institution-specific category list for classification; ignored by other tasks.
    taxonomy: list[str] | None = Field(default=None, max_length=100)
    language_hint: str | None = Field(default=None, max_length=20)
    # Values the caller knows are identifying (submitter name, phone, email). Redacted
    # before external inference in addition to pattern matches. Never logged.
    redaction_terms: list[str] = Field(default_factory=list, max_length=50)


class ResultStatus(str, Enum):
    completed = "completed"          # output produced; still advisory
    needs_review = "needs_review"    # output produced but a check failed — see review_reasons
    declined = "declined"            # model declined (safety); no output
    failed = "failed"                # no usable output


class Provenance(BaseModel):
    task: str
    prompt_version: str
    model_requested: str
    model_served: str | None
    input_sha256: str = Field(description="sha256 over the canonical request body; lets auditors tie output to input without storing it twice")
    anthropic_request_id: str | None
    input_tokens: int | None = None
    output_tokens: int | None = None
    output_sha256: str | None = Field(default=None, description="sha256 of the canonical JSON output, for the tamper-evident audit trail")
    latency_ms: int | None = None
    redaction_applied: bool = False
    redacted_values: int = 0


T = TypeVar("T")


class TaskResult(BaseModel, Generic[T]):
    request_id: str
    tenant_id: str
    status: ResultStatus
    advisory: bool = Field(default=True, description="Always true. AI output is a suggestion, never a decision.")
    requires_human_review: bool = True
    review_reasons: list[str] = Field(default_factory=list)
    output: T | None = None
    provenance: Provenance
    error: dict[str, Any] | None = None
    # "manual_triage" when the model was unavailable (rate limit, timeout, circuit open):
    # the caller should carry on without AI rather than retry.
    fallback: str | None = None
