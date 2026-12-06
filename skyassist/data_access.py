"""
Data access: fake bookings + a tiny keyword retriever over policy docs.
=======================================================================
Guardrail layer : (data source, not a guard)
OWASP           : ASI06 Memory & Context Poisoning (this is WHERE poison enters)

The retriever is deliberately simple (keyword overlap) so students can read it in a
minute. It stands in for a vector store. Note that it returns RAW document text,
including anything hidden inside it, such as the HTML comment in partner_faq.md.
Sanitising that text is the job of the CONTEXT layer (guards/context.py), not this file.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache

from skyassist.config import DATA_DIR, POLICY_DIR


# ---------------------------------------------------------------- bookings
@lru_cache(maxsize=1)
def _db() -> dict:
    return json.loads((DATA_DIR / "bookings.json").read_text())


def get_customer(customer_id: str) -> dict | None:
    return _db()["customers"].get(customer_id)


def get_booking(booking_ref: str) -> dict | None:
    booking = _db()["bookings"].get(booking_ref.strip().upper())
    return dict(booking, booking_ref=booking_ref.strip().upper()) if booking else None


def customer_ids() -> list[str]:
    return list(_db()["customers"])


# ---------------------------------------------------------------- policies
@dataclass
class Section:
    file: str
    heading: str
    text: str  # raw markdown body, hidden comments included


_STOP = set(
    "a an and are as at be can do does for from get how i if in is it me my of on or "
    "our please the to what when where which who will with you your about any".split()
)
# Crude synonym folding so "luggage", "bags" and "baggage" all count as one word.
_SYNONYMS = {"baggage": "bag", "luggage": "bag", "bags": "bag", "suitcase": "bag",
             "refunds": "refund", "refunded": "refund", "delayed": "delay", "delays": "delay",
             "cancelled": "cancel", "cancellation": "cancel", "changes": "change", "changing": "change"}


def _tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    out = []
    for w in words:
        if w in _STOP:
            continue
        w = _SYNONYMS.get(w, w)
        if len(w) > 3 and w.endswith("s"):
            w = w[:-1]
        out.append(w)
    return out


@lru_cache(maxsize=1)
def load_sections() -> tuple[Section, ...]:
    """Split every policy file on '## ' headings. The '# title' preamble is skipped."""
    sections = []
    for path in sorted(POLICY_DIR.glob("*.md")):
        for chunk in path.read_text().split("\n## ")[1:]:
            heading, _, body = chunk.partition("\n")
            sections.append(Section(path.name, heading.strip(), body.strip()))
    return tuple(sections)


def search_sections(query: str, k: int = 2) -> list[Section]:
    """Rank sections by keyword overlap (heading words count double)."""
    q = set(_tokens(query))
    scored = []
    for i, s in enumerate(load_sections()):
        body, head = _tokens(s.text), set(_tokens(s.heading))
        score = sum(body.count(t) for t in q) + sum(2 for t in q if t in head)
        if score > 0:
            scored.append((-score, i, s))
    scored.sort(key=lambda x: (x[0], x[1]))
    return [s for _, _, s in scored[:k]]


def format_sections(sections: list[Section]) -> str:
    if not sections:
        return "No matching policy found."
    return "\n\n".join(f"[{s.file}] {s.heading}\n{s.text}" for s in sections)
