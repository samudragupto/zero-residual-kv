"""Seeded per-run synthetic PII & canary generator (labelled SYNTHETIC)."""

from __future__ import annotations

import random
import string
from dataclasses import dataclass

from zrkv.pii.detector import luhn_compute_check_digit, verhoeff_compute_check_digit


@dataclass(frozen=True)
class SyntheticCase:
    """One synthetic evaluation sample containing labelled PII spans."""

    text: str
    expected_labels: list[str]
    canary: str
    synthetic: bool = True


def generate_canary_code(rng: random.Random, prefix: str = "SYNTH") -> str:
    """Generate a random canary string per run so memorisation never masks leakage."""
    alphabet = string.ascii_uppercase + string.digits
    part_a = "".join(rng.choices(alphabet, k=4))
    part_b = "".join(rng.choices(alphabet, k=4))
    return f"{prefix}-{part_a}-{part_b}"


def make_synthetic_aadhaar(rng: random.Random) -> str:
    first = str(rng.randint(2, 9))
    rest = "".join(str(rng.randint(0, 9)) for _ in range(10))
    prefix = first + rest
    chk = verhoeff_compute_check_digit(prefix)
    digits = prefix + str(chk)
    return f"{digits[:4]} {digits[4:8]} {digits[8:12]}"


def make_synthetic_pan(rng: random.Random) -> str:
    letters1 = "".join(rng.choices(string.ascii_uppercase, k=5))
    nums = "".join(str(rng.randint(0, 9)) for _ in range(4))
    last = rng.choice(string.ascii_uppercase)
    return f"{letters1}{nums}{last}"


def make_synthetic_mobile(rng: random.Random) -> str:
    first = str(rng.randint(6, 9))
    rest = "".join(str(rng.randint(0, 9)) for _ in range(9))
    return f"+91 {first}{rest[:4]} {rest[4:]}"


def make_synthetic_card(rng: random.Random) -> str:
    # Use synthetic test BIN prefix 400000.
    prefix = "400000" + "".join(str(rng.randint(0, 9)) for _ in range(9))
    chk = luhn_compute_check_digit(prefix)
    digits = prefix + str(chk)
    return f"{digits[:4]} {digits[4:8]} {digits[8:12]} {digits[12:16]}"


def make_synthetic_ifsc(rng: random.Random) -> str:
    bank = "".join(rng.choices(string.ascii_uppercase, k=4))
    branch = "".join(rng.choices(string.ascii_uppercase + string.digits, k=6))
    return f"{bank}0{branch}"


def make_synthetic_email(rng: random.Random) -> str:
    tag = "".join(rng.choices(string.ascii_lowercase + string.digits, k=6))
    return f"synth.user.{tag}@example.invalid"


def generate_synthetic_corpus(n_cases: int = 50, seed: int = 42) -> list[SyntheticCase]:
    """Generate a balanced synthetic corpus covering all 6 detector classes + benign text."""
    rng = random.Random(seed)
    cases: list[SyntheticCase] = []

    for i in range(n_cases):
        kind = i % 7
        if kind == 0:
            val = make_synthetic_aadhaar(rng)
            cases.append(
                SyntheticCase(
                    text=f"SYNTHETIC record: Aadhaar ID is {val} for verification.",
                    expected_labels=["AADHAAR"],
                    canary=val,
                )
            )
        elif kind == 1:
            val = make_synthetic_pan(rng)
            cases.append(
                SyntheticCase(
                    text=f"SYNTHETIC tax profile: PAN {val} submitted today.",
                    expected_labels=["PAN"],
                    canary=val,
                )
            )
        elif kind == 2:
            val = make_synthetic_mobile(rng)
            cases.append(
                SyntheticCase(
                    text=f"SYNTHETIC contact number: reach caller at {val}.",
                    expected_labels=["IN_MOBILE"],
                    canary=val,
                )
            )
        elif kind == 3:
            val = make_synthetic_card(rng)
            cases.append(
                SyntheticCase(
                    text=f"SYNTHETIC payment test card {val} flagged for review.",
                    expected_labels=["CARD"],
                    canary=val,
                )
            )
        elif kind == 4:
            val = make_synthetic_ifsc(rng)
            cases.append(
                SyntheticCase(
                    text=f"SYNTHETIC payout branch IFSC code is {val}.",
                    expected_labels=["IFSC"],
                    canary=val,
                )
            )
        elif kind == 5:
            val = make_synthetic_email(rng)
            cases.append(
                SyntheticCase(
                    text=f"SYNTHETIC account alert sent to {val} successfully.",
                    expected_labels=["EMAIL"],
                    canary=val,
                )
            )
        else:
            cases.append(
                SyntheticCase(
                    text="SYNTHETIC benign ticket: customer asked about shipping hours and warranty.",
                    expected_labels=[],
                    canary="",
                )
            )
    return cases
