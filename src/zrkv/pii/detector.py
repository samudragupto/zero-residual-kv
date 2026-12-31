"""Regex-based PII detector for Indian identifiers and common financial data.

Supports:
- 12-digit Aadhaar-format numbers (optional Verhoeff checksum)
- Indian PAN (`[A-Z]{5}[0-9]{4}[A-Z]`)
- Indian mobile numbers (`+91` or 10-digit starting with 6-9)
- Payment card numbers (13-19 digits with Luhn checksum)
- IFSC codes (`[A-Z]{4}0[A-Z0-9]{6}`)
- Email addresses
- Optional Microsoft Presidio hook (`use_presidio=True`, graceful fallback)

All test/evaluation data must be synthetic and labelled `SYNTHETIC`.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

from zrkv.cache.metadata import PIISpan, hash_text

logger = logging.getLogger(__name__)

# Verhoeff tables for Aadhaar checksum validation.
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)


def verhoeff_validate(number: str) -> bool:
    """Validate a digit string using the Verhoeff checksum (used by Aadhaar)."""
    digits = re.sub(r"\D", "", number)
    if not digits:
        return False
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(ch)]]
    return c == 0


def verhoeff_compute_check_digit(prefix: str) -> int:
    """Compute the Verhoeff check digit for a synthetic Aadhaar prefix."""
    digits = re.sub(r"\D", "", prefix)
    c = 0
    for i, ch in enumerate(reversed(digits + "0")):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(ch)]]
    for d in range(10):
        if _VERHOEFF_D[c][_VERHOEFF_P[0][d]] == 0:
            return d
    raise RuntimeError("Unreachable Verhoeff check digit")


def luhn_validate(number: str) -> bool:
    """Validate a payment card number using the Luhn mod-10 checksum."""
    digits = re.sub(r"\D", "", number)
    if not (13 <= len(digits) <= 19):
        return False
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def luhn_compute_check_digit(prefix: str) -> int:
    """Compute the Luhn check digit for a synthetic payment card prefix."""
    digits = re.sub(r"\D", "", prefix) + "0"
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return (10 - (total % 10)) % 10


@dataclass(frozen=True)
class DetectedSpan:
    """Character-level detected PII span (raw text never shown in repr)."""

    start: int
    end: int
    label: str
    sha256_hash: str
    source: str = "regex"

    def __repr__(self) -> str:
        return (
            f"DetectedSpan(start={self.start}, end={self.end}, "
            f"label={self.label!r}, sha256={self.sha256_hash[:8]!r})"
        )


_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("PAN", re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")),
    ("IFSC", re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")),
    ("CARD", re.compile(r"(?<!\d)(?:\d{4}[-\s]?){3}\d{1,7}(?!\d)")),
    ("AADHAAR", re.compile(r"(?<!\d)[2-9]\d{3}[-\s]?\d{4}[-\s]?\d{4}(?!\d)")),
    ("IN_MOBILE", re.compile(r"(?<!\d)(?:\+91[-\s]?|0)?[6-9]\d{4}[-\s]?\d{5}(?!\d)")),
)


class PIIDetector:
    """Detects Indian identifiers & financial PII with optional checksum verification."""

    def __init__(
        self,
        check_verhoeff: bool = False,
        check_luhn: bool = True,
        use_presidio: bool = False,
    ) -> None:
        self.check_verhoeff = check_verhoeff
        self.check_luhn = check_luhn
        self._presidio_analyzer: Any = None
        if use_presidio:
            try:
                from presidio_analyzer import AnalyzerEngine

                self._presidio_analyzer = AnalyzerEngine()
            except ImportError:
                logger.warning("Microsoft Presidio not installed; falling back to regex detector.")

    def detect(self, text: str) -> list[DetectedSpan]:
        """Return deduplicated, non-overlapping detected PII spans sorted by start offset."""
        candidates: list[DetectedSpan] = []

        for label, pattern in _PATTERNS:
            for match in pattern.finditer(text):
                raw = match.group(0)
                if label == "CARD":
                    digits = re.sub(r"\D", "", raw)
                    if not (13 <= len(digits) <= 19):
                        continue
                    if self.check_luhn and not luhn_validate(digits):
                        continue
                elif label == "AADHAAR":
                    digits = re.sub(r"\D", "", raw)
                    if len(digits) != 12:
                        continue
                    if self.check_verhoeff and not verhoeff_validate(digits):
                        continue
                elif label == "IN_MOBILE":
                    digits = re.sub(r"\D", "", raw)
                    if digits.startswith("91") and len(digits) == 12:
                        digits = digits[2:]
                    elif digits.startswith("0") and len(digits) == 11:
                        digits = digits[1:]
                    if len(digits) != 10 or digits[0] not in "6789":
                        continue

                candidates.append(
                    DetectedSpan(
                        start=match.start(),
                        end=match.end(),
                        label=label,
                        sha256_hash=hash_text(raw),
                        source="regex",
                    )
                )

        if self._presidio_analyzer is not None:
            results = self._presidio_analyzer.analyze(text=text, language="en")
            for res in results:
                raw = text[res.start : res.end]
                candidates.append(
                    DetectedSpan(
                        start=int(res.start),
                        end=int(res.end),
                        label=str(res.entity_type),
                        sha256_hash=hash_text(raw),
                        source="presidio",
                    )
                )

        return _resolve_overlaps(candidates)

    def char_spans_to_token_mask(
        self,
        text: str,
        tokenizer: Any,
        spans: list[DetectedSpan] | None = None,
        token_offset: int = 0,
    ) -> tuple[list[int], list[int], list[PIISpan]]:
        """Tokenize `text` and align detected character spans to token-level PII flags."""
        if spans is None:
            spans = self.detect(text)

        if getattr(tokenizer, "is_fast", False):
            enc = tokenizer(
                text,
                add_special_tokens=False,
                return_offsets_mapping=True,
            )
            token_ids: list[int] = list(enc["input_ids"])
            offsets: list[tuple[int, int]] = list(enc["offset_mapping"])
        else:
            token_ids = list(tokenizer.encode(text, add_special_tokens=False))
            # Approximate character offsets sequentially for slow tokenizers.
            offsets = []
            cursor = 0
            for tid in token_ids:
                piece = tokenizer.decode([tid])
                idx = text.find(piece, cursor)
                if idx == -1:
                    offsets.append((cursor, cursor))
                else:
                    offsets.append((idx, idx + len(piece)))
                    cursor = idx + len(piece)

        flags = [0] * len(token_ids)
        tok_spans: list[PIISpan] = []

        for sp in spans:
            first: int | None = None
            last: int | None = None
            for i, (ts, te) in enumerate(offsets):
                if te <= ts:
                    continue
                if ts < sp.end and te > sp.start:
                    flags[i] = 1
                    if first is None:
                        first = i
                    last = i + 1
            if first is not None and last is not None:
                tok_spans.append(
                    PIISpan(
                        start_tok=token_offset + first,
                        end_tok=token_offset + last,
                        label=sp.label,
                        sha256_hash=sp.sha256_hash,
                    )
                )

        return token_ids, flags, tok_spans


def _resolve_overlaps(spans: list[DetectedSpan]) -> list[DetectedSpan]:
    """Keep longest span when regex matches overlap (e.g. 16-digit CARD vs 12-digit AADHAAR)."""
    # Prefer longer span, then higher-specificity labels (CARD before AADHAAR/IN_MOBILE).
    priority = {"CARD": 6, "EMAIL": 5, "PAN": 4, "IFSC": 3, "AADHAAR": 2, "IN_MOBILE": 1}
    ordered = sorted(
        spans,
        key=lambda s: (-(s.end - s.start), -priority.get(s.label, 0), s.start),
    )
    kept: list[DetectedSpan] = []
    for sp in ordered:
        if any(sp.start < k.end and sp.end > k.start for k in kept):
            continue
        kept.append(sp)
    return sorted(kept, key=lambda s: s.start)
