"""HTTP surface. Reachable only from the HakiFlow API on the internal network.

POST /v1/tasks/{task}   signed TaskRequest -> TaskResult
GET  /healthz           liveness (unsigned, reveals nothing)
"""

from __future__ import annotations

import json
import logging
import time

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from pydantic import ValidationError

from .config import Settings
from .llm import LLM, make_llm
from .redaction import load_presidio
from .schemas import TaskRequest
from .security import InMemoryNonceStore, NonceStore, SignatureError, Verifier
from .tasks import TASKS, run_task

log = logging.getLogger("hakiflow_ai")
audit = logging.getLogger("hakiflow_ai.audit")


def create_app(settings: Settings | None = None, llm: LLM | None = None, nonces: NonceStore | None = None) -> FastAPI:
    settings = settings or Settings()
    if not settings.signing_keys:
        raise RuntimeError("HAKIFLOW_AI_SIGNING_KEYS is not set; refusing to start without request signing")
    verifier = Verifier(settings.signing_keys, nonces or InMemoryNonceStore(), settings.clock_skew_seconds)
    llm = llm or make_llm(settings)
    presidio = None
    if settings.redact_names == "presidio":
        presidio = load_presidio()  # fail at startup, not on the first request
    if not settings.redaction_enabled:
        log.warning("PII redaction is OFF (provider %s). Only use this with a local model.", settings.provider)

    app = FastAPI(title="HakiFlow AI", docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/healthz")
    def healthz() -> dict:
        return {"ok": True}

    @app.post("/v1/tasks/{task}")
    async def task_endpoint(task: str, request: Request) -> JSONResponse:
        started = time.monotonic()
        declared = request.headers.get("content-length")
        if declared and int(declared) > settings.max_body_bytes:
            return _err(413, "body_too_large")
        body = await request.body()
        if len(body) > settings.max_body_bytes:
            return _err(413, "body_too_large")

        try:
            key_id = verifier.verify(dict(request.headers), request.method, request.url.path, body)
        except SignatureError as e:
            log.warning("rejected unsigned/invalid request: %s", e)
            return _err(401, "unauthorized")  # same answer for every failure

        spec = TASKS.get(task)
        if spec is None:
            return _err(404, "unknown_task")
        try:
            req = TaskRequest.model_validate(json.loads(body))
        except (json.JSONDecodeError, ValidationError):
            return _err(422, "invalid_request")
        if sum(len(d.text) for d in req.documents) > settings.max_input_chars:
            # Never truncate silently: the caller must split the material.
            return _err(413, "input_too_large")

        # Blocking model call: run it off the event loop so other requests are not stalled.
        result = await run_in_threadpool(run_task, spec, req, llm, settings.model, redact=settings.redaction_enabled, presidio=presidio)

        # Audit line: identifiers and hashes only, never document text or model output.
        audit.info(json.dumps({
            "event": "ai_task",
            "task": task,
            "key_id": key_id,
            "request_id": req.context.request_id,
            "tenant_id": req.context.tenant_id,
            "case_ref": req.context.case_ref,
            "actor_id": req.context.actor_id,
            "status": result.status.value,
            "review_reasons": result.review_reasons,
            "prompt_version": result.provenance.prompt_version,
            "model_served": result.provenance.model_served,
            "model_id": result.provenance.model_served or result.provenance.model_requested,
            "input_sha256": result.provenance.input_sha256,
            "output_sha256": result.provenance.output_sha256,
            "latency_ms": result.provenance.latency_ms,
            "redaction_applied": result.provenance.redaction_applied,
            "redacted_values": result.provenance.redacted_values,
            "fallback": result.fallback,
            "anthropic_request_id": result.provenance.anthropic_request_id,
            "duration_ms": int((time.monotonic() - started) * 1000),
        }))
        return JSONResponse(result.model_dump(mode="json"))

    return app


def _err(status: int, code: str) -> JSONResponse:
    return JSONResponse({"error": code}, status_code=status)
