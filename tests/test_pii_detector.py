"""Golden-file, checksum, and precision/recall tests for synthetic PII detector."""

from __future__ import annotations

import json
from pathlib import Path

from zrkv.pii.canary import (
    generate_canary_code,
    generate_synthetic_corpus,
    make_synthetic_aadhaar,
    make_synthetic_card,
)
from zrkv.pii.detector import (
    PIIDetector,
    luhn_validate,
    verhoeff_validate,
)


def test_luhn_and_verhoeff_validators() -> None:
    import random

    rng = random.Random(99)
    for _ in range(10):
        card = make_synthetic_card(rng)
        assert luhn_validate(card)
        bad_card = card[:-1] + str((int(card[-1]) + 1) % 10)
        assert not luhn_validate(bad_card)

        aadhaar = make_synthetic_aadhaar(rng)
        assert verhoeff_validate(aadhaar)
        bad_aadhaar = aadhaar[:-1] + str((int(aadhaar[-1]) + 1) % 10)
        assert not verhoeff_validate(bad_aadhaar)

    assert not luhn_validate("12345")
    assert not verhoeff_validate("")


def test_golden_file_pii_detection() -> None:
    golden_path = Path(__file__).parent / "data" / "pii_golden.json"
    data = json.loads(golden_path.read_text(encoding="utf-8"))
    detector = PIIDetector(check_verhoeff=False, check_luhn=True)

    for case in data["cases"]:
        spans = detector.detect(case["text"])
        got = [s.label for s in spans]
        assert got == case["expected_labels"], f"Mismatch on {case['text']!r}: {got}"
        # __repr__ must never expose raw PII text.
        for sp in spans:
            assert "4111" not in repr(sp)
            assert "ABCDE1234F" not in repr(sp)


def test_synthetic_corpus_precision_and_recall() -> None:
    corpus = generate_synthetic_corpus(n_cases=70, seed=2027)
    detector = PIIDetector(check_verhoeff=True, check_luhn=True)

    tp = fp = fn = 0
    for case in corpus:
        pred = set(s.label for s in detector.detect(case.text))
        gold = set(case.expected_labels)
        tp += len(pred & gold)
        fp += len(pred - gold)
        fn += len(gold - pred)

    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    assert precision == 1.0, f"Unexpected false positives: precision={precision:.3f}"
    assert recall == 1.0, f"Unexpected false negatives: recall={recall:.3f}"


def test_canary_uniqueness_and_token_mask_alignment() -> None:
    import random

    rng = random.Random(7)
    c1 = generate_canary_code(rng)
    c2 = generate_canary_code(rng)
    assert c1 != c2
    assert c1.startswith("SYNTH-")

    class _DummySlowTokenizer:
        is_fast = False

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            self._pieces = text.split(" ")
            return list(range(len(self._pieces)))

        def decode(self, ids: list[int]) -> str:
            return self._pieces[ids[0]]

    tok = _DummySlowTokenizer()
    det = PIIDetector(check_luhn=True)
    text = "SYNTHETIC card 4111111111111111 end"
    tids, flags, tok_spans = det.char_spans_to_token_mask(text, tok, token_offset=10)
    assert len(tids) == len(flags) == 4
    assert flags == [0, 0, 1, 0]
    assert len(tok_spans) == 1
    assert tok_spans[0].start_tok == 12
    assert tok_spans[0].end_tok == 13
    assert "4111111111111111" not in repr(tok_spans[0])
