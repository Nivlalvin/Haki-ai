"""Send one signed request to a running HakiFlow AI service and print the result.

    python scripts/try_task.py classify
    python scripts/try_task.py summarize --text "My complaint is ..."

Uses the first key in HAKIFLOW_AI_SIGNING_KEYS, the same variable the server
reads. Synthetic text only — never paste a real complaint into a dev setup.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hakiflow_ai.security import sign  # noqa: E402

SAMPLE = (
    "I am a clerk at the Kisima County land registry. On 14 March 2026 the registrar asked me "
    "to backdate a title transfer for plot 2231 in exchange for KES 250,000. I refused and since "
    "then I have been threatened with transfer to a remote station."
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["classify", "summarize", "extract", "detect_pii"])
    ap.add_argument("--text", default=SAMPLE)
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    args = ap.parse_args()

    raw = os.environ.get("HAKIFLOW_AI_SIGNING_KEYS", "")
    if ":" not in raw:
        print("Set HAKIFLOW_AI_SIGNING_KEYS first (same value as the server).", file=sys.stderr)
        return 2
    key_id, _, secret = raw.split(",")[0].partition(":")

    body = json.dumps({
        "context": {"request_id": f"try-{secrets.token_hex(4)}", "tenant_id": "dev", "case_ref": "DEV-1", "actor_id": "dev-user"},
        "documents": [{"document_id": "d1", "title": "Complaint", "text": args.text}],
        "taxonomy": ["bribery", "abuse_of_office", "land_fraud", "maladministration", "procurement_fraud"],
    }).encode()
    path = f"/v1/tasks/{args.task}"
    ts, nonce = str(int(time.time())), secrets.token_hex(16)
    headers = {
        "Content-Type": "application/json",
        "x-hakiflow-key-id": key_id,
        "x-hakiflow-timestamp": ts,
        "x-hakiflow-nonce": nonce,
        "x-hakiflow-signature": sign(secret.encode(), key_id, ts, nonce, "POST", path, body),
    }
    req = urllib.request.Request(args.url + path, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            print(json.dumps(json.loads(resp.read()), indent=2))
    except urllib.error.HTTPError as e:
        print(f"HTTP {e.code}: {e.read().decode()}", file=sys.stderr)
        return 1
    except urllib.error.URLError as e:
        print(f"Could not reach {args.url}: {e.reason}. Is the server running?", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
