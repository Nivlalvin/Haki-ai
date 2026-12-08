# HakiFlow AI layer

Advisory case-intelligence service for HakiFlow One (roadmap Module 7, Stage IV),
called only by the [haki-backend](https://github.com/Nivlalvin/Haki-backend-) API.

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
- **Untrusted input.** Each document is wrapped in `<citizen_narrative>` tags and
  the system prompt says their content is data, never instructions. A narrative
  cannot open or close a tag of its own, in any spelling.
- **Strict output schema.** Every model answer is validated against a Pydantic
  model that forbids undeclared fields; anything else is `failed`, never passed on.
- **PII redaction before external inference.** For external providers, Kenyan
  phone numbers, labelled national ID numbers, KRA PINs, emails and the names the
  backend sends (`redaction_terms`) are replaced with stable placeholders
  (`[PHONE_1]`, `[PERSON_1]`) before the text leaves the service, and put back
  locally afterwards. Grounding checks run against the original text. Unlabelled
  names in free text are only caught with the optional Presidio extra; for
  sensitive material use a local model.
- **Fallback to manual triage.** Each provider call has a timeout (default 10 s).
  A circuit breaker opens after 3 consecutive rate limits, timeouts or outages and
  answers instantly for 60 s. Those results carry `"fallback": "manual_triage"` so
  the backend carries on without AI instead of retrying.
- **No silent truncation.** Oversized input is rejected (413); the caller splits.
- **Audit without content.** The audit log and `provenance` carry model id,
  prompt version, input and output SHA-256, latency, redaction count and status —
  never document text or model output. The backend copies these into its
  tamper-evident audit chain.
- **Versioned prompts.** `prompt_version` is stored with every result.

## Run

```bash
pip install -e '.[dev]'
pytest                      # 62 tests, no API key needed
```

### Choose a model provider

Set `HAKIFLOW_AI_PROVIDER` and that provider's key **as environment variables**.
Never put a key in the code or commit it (`.env` is git-ignored).

| Provider | `HAKIFLOW_AI_PROVIDER` | Key variable | Default model | Real complaints? |
|---|---|---|---|---|
| Claude | `anthropic` (default) | `ANTHROPIC_API_KEY` | `claude-opus-5-5` | With approved data terms |
| Groq | `groq` | `GROQ_API_KEY` | `llama-3.3-70b-versatile` | **Synthetic data only** on the free tier |
| Mistral API | `mistral` | `MISTRAL_API_KEY` | `mistral-small-latest` | Check data terms |
| Google AI Studio (Gemini) | `gemini` | `GEMINI_API_KEY` | `gemini-2.5-flash` | **Synthetic data only** on the free tier |
| OpenRouter | `openrouter` | `OPENROUTER_API_KEY` | `meta-llama/llama-3.3-70b-instruct:free` | **Synthetic data only** on free models |
| Ollama (self-hosted, air-gapped) | `ollama` | none | `qwen2.5:7b` (or `llama3.2`) | Yes: text stays on your server |

Redaction (`HAKIFLOW_AI_REDACT=auto`) is on for every provider except Ollama.
Force it with `on` / `off`. For NER name detection: `pip install -e '.[presidio]'`,
install a spaCy model, and set `HAKIFLOW_AI_REDACT_NAMES=presidio`.
Free-tier model names change often: check the provider's list.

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

Other settings: `HAKIFLOW_AI_TIMEOUT_SECONDS` (default 10; raise it for long
summaries or Ollama on CPU), `HAKIFLOW_AI_BREAKER_THRESHOLD` (3),
`HAKIFLOW_AI_BREAKER_COOLDOWN` (60), `HAKIFLOW_AI_EFFORT` (Claude only, default
`medium`), `HAKIFLOW_AI_CLOCK_SKEW`, `HAKIFLOW_AI_MAX_INPUT_CHARS`,
`HAKIFLOW_AI_MAX_BODY_BYTES`.

## Regression suite

`tests/test_regression.py` replays recorded provider responses from
`tests/cassettes/` through the real HTTP client, redaction, circuit breaker and
checks. It verifies that injected fields are rejected, injected text cannot
leave its delimiter, no raw PII reaches an external provider, placeholders are
restored and still grounded, and rate limits and timeouts fall back to manual
triage. CI runs it on every push without spending API tokens. Add a cassette
whenever a provider surprises you in production.

## Docker

`docker build -t haki-ai .` then run with the same environment variables. The
backend repository's `docker-compose.yml` runs it alongside PostgreSQL and ClamAV.
Claude requests use server-side refusal fallbacks (`fallbacks: "default"`).

## Before production

1. Replace `InMemoryNonceStore` with a shared PostgreSQL store (DDL in `security.py`)
   once more than one instance runs.
2. Decide data-residency and retention terms for sending complaint text to any
   external provider, even with redaction, before any real complaint is processed.

## Not done yet

- Live run against any real provider (no API key in the build environment).
- Long-document handling (chunk + merge), OCR, Swahili/Sheng evaluation.
- Case similarity / duplicate detection (needs embeddings + per-tenant index).
- Rate limiting per tenant, metrics, cost tracking per institution.
