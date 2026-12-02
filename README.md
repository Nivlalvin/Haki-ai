# HakiFlow AI layer (candidate)

Advisory case-intelligence service for HakiFlow One (roadmap Module 7, Stage IV).
Built outside the main repository because this session could not read
`AD-Group-Africa/Haki-Flow-System-`. **Reconcile with the existing Python AI
service before merging** — see "Merging" below.

## What it does

Four tasks, each a single model call followed by deterministic checks:

| Task | Output | Always flagged for review when |
|---|---|---|
| `classify` | category (from the institution's taxonomy), suggested priority, urgency signals, protected-disclosure flag | category outside taxonomy, urgent, possible whistleblower, embedded instructions, low confidence |
| `summarize` | neutral summary, key points and allegations with quotes, open questions, contradictions | a point has no quote, documents contradict |
| `extract` | parties, institutions, dates, amounts, references, timeline | — |
| `detect_pii` | spans to redact before sharing | submitter still identifiable |

Every task: any quote not found verbatim in the cited document → `needs_review`
with `ungrounded_quote`. A safety decline → `declined`. A response served by a
fallback model → flagged.

## Rules this layer enforces

- **Advisory only.** `advisory: true` and `requires_human_review: true` on every
  result. No endpoint changes a case. The API stores output as a suggestion a
  named officer accepts, edits or rejects.
- **Signed boundary.** HMAC-SHA256 over method, path, timestamp, nonce and body
  hash; key ids for rotation; 5-minute window; nonce replay protection. The
  service will not start without keys.
- **No authorization here.** The API sends only documents the actor may read.
  `tenant_id` and `actor_id` travel inside the signed body.
- **Untrusted input.** Documents are wrapped in tags and the model is told they
  are data; a document cannot close its own tag.
- **No silent truncation.** Oversized input is rejected (413); the caller splits.
- **Audit without content.** The audit log carries ids, hashes, prompt version,
  model and status — never document text or model output.
- **Versioned prompts.** `prompt_version` is stored with every result.

## Run

```bash
pip install -e '.[dev]'
pytest                      # 39 tests, no API key needed (fake model)
```

### Choose a model provider

Set `HAKIFLOW_AI_PROVIDER` and that provider's key **as environment variables**.
Never put a key in the code or commit it (`.env` is git-ignored).

| Provider | `HAKIFLOW_AI_PROVIDER` | Key variable | Default model | Real complaints? |
|---|---|---|---|---|
| Claude | `anthropic` (default) | `ANTHROPIC_API_KEY` | `claude-opus-5-5` | With approved data terms |
| Groq | `groq` | `GROQ_API_KEY` | `llama-3.3-70b-versatile` | **Synthetic data only** on the free tier |
| Mistral API | `mistral` | `MISTRAL_API_KEY` | `mistral-small-latest` | Check data terms |
| Ollama (self-hosted) | `ollama` | none | `mistral-small` | Yes: text stays on your server |

Override the model with `HAKIFLOW_AI_MODEL` (check the provider's current model
list) and the address with `HAKIFLOW_AI_BASE_URL` (e.g. Ollama on another machine:
`http://gpu-box:11434/v1`).

### Example: Groq

```bash
export HAKIFLOW_AI_PROVIDER=groq
export GROQ_API_KEY=gsk_...                       # from console.groq.com
export HAKIFLOW_AI_SIGNING_KEYS="dev:$(python -c 'import secrets;print(secrets.token_hex(24))')"

uvicorn 'hakiflow_ai.app:create_app' --factory --port 8090

# in a second terminal, with the same HAKIFLOW_AI_SIGNING_KEYS exported:
python scripts/try_task.py classify
python scripts/try_task.py summarize --text "Your synthetic complaint here"

# or skip the server and score the provider on the synthetic eval set:
python evals/run_classify_eval.py
```

The service only accepts signed requests, so use `scripts/try_task.py` (or the
HakiFlow API) to call it; plain `curl` gets `401`.

Other settings: `HAKIFLOW_AI_EFFORT` (Claude only, default `medium`),
`HAKIFLOW_AI_CLOCK_SKEW`, `HAKIFLOW_AI_MAX_INPUT_CHARS`, `HAKIFLOW_AI_MAX_BODY_BYTES`.
Claude requests use server-side refusal fallbacks (`fallbacks: "default"`).

## Merging into the main repository

1. Compare `security.py` with the existing signer/verifier and keep **one** scheme.
2. Replace `InMemoryNonceStore` with the existing PostgreSQL replay store.
3. Map `TaskResult` onto the API's tables: an `ai_suggestion` row per result
   (status, review_reasons, output JSON, provenance) plus the officer's decision
   (accepted / edited / rejected, by whom, when).
4. Decide data-residency and retention terms for sending complaint text to the
   model provider before any real complaint is processed.

## Not done yet

- Live run against any real provider (no API key in the build environment).
- Long-document handling (chunk + merge), OCR, Swahili/Sheng evaluation.
- Case similarity / duplicate detection (needs embeddings + per-tenant index).
- Rate limiting per tenant, metrics, cost tracking per institution.
