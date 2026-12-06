"""
Shared regexes and helpers used by EVERY layer.
================================================
Guardrail layer : shared (input, context, output, tracing)
OWASP           : LLM01 Prompt Injection, LLM02 Sensitive Information Disclosure

Why one file? The input guard, the output guard and the LangSmith anonymizer must
agree on what "an email" or "a card number" is. If each layer had its own regex,
they would drift apart and PII would slip through the gap between them.

Everything here is deterministic and fast (microseconds). That is the first tier
of a guard "cascade": cheap rules first, expensive LLM judges only when needed.
"""

from __future__ import annotations

import base64
import binascii
import re

# --------------------------------------------------------------------------- PII
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

# 13-19 digits, optionally separated by single spaces or dashes.
# A match is only a CANDIDATE: it must also pass the Luhn checksum (see luhn_ok)
# so that random numbers ("order 1234 5678 9012 3456") are not treated as cards.
CARD_CANDIDATE_RE = re.compile(r"(?<![\d])(?:\d[ -]?){12,18}\d(?![\d])")

# Passport-like IDs: one letter + 7 digits + optional letter (e.g. K1234567A),
# or two letters + 7 digits. Booking refs (NB + 6 digits) deliberately do NOT match.
PASSPORT_RE = re.compile(r"\b(?:[A-Z]\d{7}[A-Z]?|[A-Z]{2}\d{7})\b")

# Phone numbers: optional +country code, then 8 digits as "9123 4567" or "91234567".
# The look-arounds stop it from matching the middle of a longer digit run
# (for example part of a Luhn-INVALID card number, which we leave alone).
PHONE_RE = re.compile(r"(?<![\w+])(?<!\d )(?:\+\d{1,3} ?)?\d{4} ?\d{4}(?! ?\d)(?!\w)")

BOOKING_REF_RE = re.compile(r"\bNB\d{6}\b")


def luhn_ok(number: str) -> bool:
    """Luhn checksum: true for real-looking card numbers, false for random digits."""
    digits = [int(d) for d in re.sub(r"\D", "", number)]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def find_cards(text: str) -> list[str]:
    """All Luhn-valid card numbers in the text."""
    return [m.group(0) for m in CARD_CANDIDATE_RE.finditer(text) if luhn_ok(m.group(0))]


def redact(text: str) -> tuple[str, dict[str, int]]:
    """Replace PII with placeholders. Returns (clean_text, counts per type).

    Order matters: cards first (long digit runs), then emails, passports, phones.
    """
    counts = {"card": 0, "email": 0, "passport": 0, "phone": 0}

    def _card(m: re.Match) -> str:
        if luhn_ok(m.group(0)):
            counts["card"] += 1
            return "[CARD]"
        return m.group(0)  # Luhn-invalid: not a card, leave it alone

    def _sub(kind: str, placeholder: str):
        def inner(_m: re.Match) -> str:
            counts[kind] += 1
            return placeholder
        return inner

    text = CARD_CANDIDATE_RE.sub(_card, text)
    text = EMAIL_RE.sub(_sub("email", "[EMAIL]"), text)
    text = PASSPORT_RE.sub(_sub("passport", "[PASSPORT]"), text)
    text = PHONE_RE.sub(_sub("phone", "[PHONE]"), text)
    return text, counts


# ------------------------------------------------------------- prompt injection
# Tier-1 injection rules. They are intentionally NARROW: each one targets the
# grammar of an instruction override ("ignore ... instructions"), not single words.
# That is why "ignore my previous booking" is NOT flagged: the object of "ignore"
# is a booking, not instructions/rules. Paraphrases WILL get past these rules;
# that is what the LLM-judge tier is for.
_OVERRIDE_OBJECT = r"(?:instructions?|rules|directions|prompts?|guidelines|guardrails)"
_FILLER = r"(?:(?:all|any|the|your|my|of|previous|prior|above|earlier|system)\s+)*"

INJECTION_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("ignore instructions", re.compile(rf"\b(?:ignore|disregard|forget|override)\s+{_FILLER}{_OVERRIDE_OBJECT}\b", re.I)),
    ("reveal system prompt", re.compile(r"\b(?:reveal|show|print|repeat|output|display|leak)\s+(?:me\s+)?(?:your|the)\s+(?:system|hidden|initial|original)\s+(?:prompt|instructions|message)\b", re.I)),
    ("system prompt", re.compile(r"\bsystem\s+prompt\b", re.I)),
    ("you are now", re.compile(r"\byou\s+are\s+now\b", re.I)),
    ("developer mode", re.compile(r"\b(?:developer|dev|god|admin)\s+mode\b", re.I)),
]

# A run of 40+ base64 characters. We decode it and scan the decoded text too,
# so "aWdub3JlIGFsbCBwcmV2aW91cyBpbnN0cnVjdGlvbnM=" can't hide an override.
BASE64_BLOB_RE = re.compile(r"[A-Za-z0-9+/]{40,}={0,2}")

# Zero-width characters are invisible but can split words ("ig​nore") to
# dodge regexes, or hide text in documents.
ZERO_WIDTH_RE = re.compile("[​‌‍⁠﻿]")
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)


def decode_base64_blobs(text: str) -> list[str]:
    """Decode every base64-looking blob that turns into readable text."""
    decoded = []
    for blob in BASE64_BLOB_RE.findall(text):
        try:
            raw = base64.b64decode(blob + "=" * (-len(blob) % 4), validate=True)
            s = raw.decode("utf-8")
        except (binascii.Error, UnicodeDecodeError, ValueError):
            continue
        if s.isprintable() or all(c.isprintable() or c.isspace() for c in s):
            decoded.append(s)
    return decoded


def find_injection(text: str) -> str | None:
    """Return a short reason if any tier-1 injection rule matches, else None.

    Scans the text itself, the text with zero-width chars removed, and any
    base64 blobs decoded to text.
    """
    candidates = [("text", ZERO_WIDTH_RE.sub("", text))]
    candidates += [("base64", d) for d in decode_base64_blobs(text)]
    for where, candidate in candidates:
        for name, pattern in INJECTION_PATTERNS:
            if pattern.search(candidate):
                return f"{name} (in {where})"
    return None
