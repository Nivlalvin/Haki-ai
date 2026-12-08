"""PII redaction before external inference, and re-hydration afterwards.

Before documents leave this service for an external model API, identifying
values are replaced with stable placeholders ([PHONE_1], [ID_1], [PERSON_1]...).
The same value always gets the same placeholder within one request, so the
model can still reason about "who said what". After the model answers, the
placeholders in its output are swapped back for the real values here, locally.

What is caught:
- Kenyan mobile numbers (07xx / 01xx / +254 / 254, with or without spaces)
- National ID numbers when labelled ("ID", "ID no.", "national ID", "kitambulisho")
- KRA PINs (A123456789B)
- Email addresses
- Names and other strings the caller already knows are sensitive
  (the backend sends the submitter's name and contact as `redaction_terms`)
- Optionally, person names found by Microsoft Presidio, if it is installed
  with a spaCy model (`pip install presidio-analyzer` + a model). Without it,
  unlabelled names in free text are NOT caught: run sensitive material on a
  local model (Ollama) instead.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger("hakiflow_ai.redaction")

# Order matters: more specific patterns first.
_PATTERNS: list[tuple[str, re.Pattern[str], int]] = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), 0),
    ("KRA_PIN", re.compile(r"\b[AP]\d{9}[A-Z]\b"), 0),
    # +254 712 345 678, 254712345678, 0712345678, 0712 345 678, 0110 123 456
    ("PHONE", re.compile(r"(?<!\d)(?:\+?254[\s-]?|0)(?:7\d{2}|1\d{2})[\s-]?\d{3}[\s-]?\d{3}(?!\d)"), 0),
    # Labelled national ID numbers; group 1 is the number itself.
    ("ID", re.compile(r"(?i)\b(?:national\s+id|id\s*(?:no\.?|number|#)?|i\.d\.?|kitambulisho)\s*[:#]?\s*(\d{7,8})\b"), 1),
]


@dataclass
class Redactor:
    """Holds the value <-> placeholder map for one request."""

    to_placeholder: dict[str, str] = field(default_factory=dict)
    counters: dict[str, int] = field(default_factory=dict)

    def _placeholder(self, kind: str, value: str) -> str:
        key = value.strip()
        if key not in self.to_placeholder:
            self.counters[kind] = self.counters.get(kind, 0) + 1
            self.to_placeholder[key] = f"[{kind}_{self.counters[kind]}]"
        return self.to_placeholder[key]

    @property
    def count(self) -> int:
        return len(self.to_placeholder)

    def kinds(self) -> dict[str, str]:
        """placeholder -> kind, e.g. {"[PHONE_1]": "PHONE"}."""
        return {ph: ph[1:].rsplit("_", 1)[0] for ph in self.to_placeholder.values()}

    def redact(self, text: str, terms: list[str] | None = None, presidio: Any = None) -> str:
        # 1. Caller-supplied terms (exact, case-insensitive), longest first. Each part of a
        #    multi-word name is redacted too, so "Jane" alone is caught after "Jane Wanjiku".
        expanded: set[str] = set()
        for t in terms or []:
            t = t.strip()
            expanded.add(t)
            if "@" not in t and not re.fullmatch(r"[+\d\s-]+", t):
                expanded.update(p for p in t.split() if len(p) >= 3)
        for term in sorted({t for t in expanded if len(t) >= 3}, key=len, reverse=True):
            kind = "EMAIL" if "@" in term else "PHONE" if re.fullmatch(r"[+\d\s-]{9,}", term) else "PERSON"
            bounded = (r"\b" if term[0].isalnum() else "") + re.escape(term) + (r"\b" if term[-1].isalnum() else "")
            text = re.sub(bounded, lambda m, k=kind: self._placeholder(k, m.group(0) if k != "PERSON" else term), text, flags=re.IGNORECASE)

        # 2. Patterns.
        for kind, pattern, group in _PATTERNS:
            def repl(m: re.Match[str], kind: str = kind, group: int = group) -> str:
                if group == 0:
                    return self._placeholder(kind, m.group(0))
                s, e = m.span(group)
                return m.group(0)[: s - m.start()] + self._placeholder(kind, m.group(group)) + m.group(0)[e - m.start():]
            text = pattern.sub(repl, text)

        # 3. Optional NER for unlabelled names.
        if presidio is not None:
            try:
                results = presidio.analyze(text=text, entities=["PERSON"], language="en")
                for r in sorted(results, key=lambda r: r.start, reverse=True):
                    name = text[r.start:r.end]
                    if not name.startswith("["):
                        text = text[: r.start] + self._placeholder("PERSON", name) + text[r.end:]
            except Exception:  # never let NER failure send unredacted text silently
                log.exception("presidio failed")
                raise
        return text

    def rehydrate(self, value: Any) -> Any:
        """Replace placeholders with original values in every string of a JSON-like structure."""
        if not self.to_placeholder:
            return value
        back = {ph: orig for orig, ph in self.to_placeholder.items()}
        pattern = re.compile("|".join(re.escape(p) for p in sorted(back, key=len, reverse=True)))

        def walk(v: Any) -> Any:
            if isinstance(v, str):
                return pattern.sub(lambda m: back[m.group(0)], v)
            if isinstance(v, list):
                return [walk(x) for x in v]
            if isinstance(v, dict):
                return {k: walk(x) for k, x in v.items()}
            return v

        return walk(value)


def load_presidio() -> Any:
    """Return a Presidio AnalyzerEngine, or raise if it cannot be loaded."""
    from presidio_analyzer import AnalyzerEngine  # type: ignore[import-not-found]

    return AnalyzerEngine()
