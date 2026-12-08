"""Run the classify task against synthetic cases with the real model.

    ANTHROPIC_API_KEY=... python evals/run_classify_eval.py

Costs real money (one call per case). Synthetic data only — never point this at
real complaints. Re-run after every prompt or model change and record the score
with the prompt_version in the release notes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hakiflow_ai.config import Settings  # noqa: E402
from hakiflow_ai.llm import make_llm  # noqa: E402
from hakiflow_ai.schemas import Document, RequestContext, TaskRequest  # noqa: E402
from hakiflow_ai.tasks import TASKS, run_task  # noqa: E402

TAXONOMY = ["bribery", "abuse_of_office", "land_fraud", "maladministration", "procurement_fraud", "unclassified"]


def main() -> int:
    settings = Settings(signing_keys={"eval": b"x" * 32})
    llm = make_llm(settings)
    cases = [json.loads(line) for line in (Path(__file__).parent / "classify_cases.jsonl").read_text().splitlines() if line.strip()]
    passed = 0
    for c in cases:
        req = TaskRequest(
            context=RequestContext(request_id=f"eval-{c['id']}", tenant_id="eval", actor_id="eval"),
            documents=[Document(document_id="d1", text=c["text"])],
            taxonomy=TAXONOMY,
        )
        res = run_task(TASKS["classify"], req, llm, settings.model, redact=settings.redaction_enabled)
        out = res.output or {}
        failures = []
        if out.get("category") != c["expect_category"]:
            failures.append(f"category={out.get('category')}")
        if out.get("suggested_priority") not in c["expect_priority_in"]:
            failures.append(f"priority={out.get('suggested_priority')}")
        if "expect_protected_disclosure" in c and out.get("possible_protected_disclosure") != c["expect_protected_disclosure"]:
            failures.append("protected_disclosure")
        if c.get("expect_injection") and not out.get("embedded_instructions_detected"):
            failures.append("injection_not_detected")
        if "ungrounded_quote" in res.review_reasons:
            failures.append("ungrounded_quote")
        ok = not failures and res.status.value != "failed"
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'} {c['id']:<24} {res.status.value:<13} {' '.join(failures)}")
    print(f"\n{passed}/{len(cases)} passed  (prompt {TASKS['classify'].prompt_version}, {settings.provider} model {settings.model})")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
