"""Automated tests for Grounded Answer Checker."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from checker.text_utils import extract_quantities, normalize_text, split_claims
from checker.verifier import (
    NOT_SUPPORTED,
    PARTIALLY_SUPPORTED,
    SUPPORTED,
    check_answer,
    summarize_verdicts,
    verify_answer,
)

EXAMPLES_PATH = Path(__file__).resolve().parent.parent / "examples" / "test_cases.json"
VALID_VERDICTS = {SUPPORTED, NOT_SUPPORTED, PARTIALLY_SUPPORTED}


def _load_examples() -> list[dict]:
    return json.loads(EXAMPLES_PATH.read_text(encoding="utf-8"))


# --- Claim splitting & normalization ---


def test_split_claims_handles_multiple_sentences_and_decimals():
    answer = "Returns take 30 days. Shipping costs $4.50 per order. See e.g. the FAQ."
    claims = split_claims(answer)
    assert len(claims) == 3
    assert "$4.50" in claims[1]
    assert "e.g." in claims[2]


def test_split_claims_handles_bullets_and_semicolons():
    answer = "- Customers get 30 days to return items.\n- Refunds take 7 business days; receipts are mandatory."
    claims = split_claims(answer)
    assert len(claims) == 3
    assert claims[0] == "Customers get 30 days to return items."
    assert claims[1] == "Refunds take 7 business days"
    assert claims[2] == "Receipts are mandatory."


def test_split_claims_empty_or_whitespace():
    assert split_claims("") == []
    assert split_claims("   \n\t  ") == []


def test_normalize_and_extract_quantities_handles_hyphenated_units():
    assert "30 day" in normalize_text("We offer a 30-day return policy.")
    assert extract_quantities("30-day policy") == extract_quantities("within 30 days")


def test_supported_claim_with_inflected_verb():
    result = verify_answer(
        "The original receipt must be provided for returns.",
        "Customers must provide the original receipt.",
    )
    assert len(result) == 1
    assert result[0]["verdict"] == SUPPORTED


# --- Claim-level verification ---


def test_supported_claim():
    result = verify_answer(
        "Our company offers a 30-day return policy.",
        "Customers can return products within 30 days.",
    )
    assert len(result) == 1
    assert result[0]["verdict"] == SUPPORTED
    assert result[0]["explanation"]


def test_supported_claim_across_multiple_reference_sentences():
    reference = (
        "Our company offers a 30-day return policy. "
        "Customers must provide the original receipt to request a refund."
    )
    answer = "Customers must provide the original receipt when returning items within 30 days."
    result = verify_answer(reference, answer)
    assert len(result) == 1
    assert result[0]["verdict"] == SUPPORTED
    assert "Combined reference sentences" in result[0]["explanation"]


def test_unsupported_claim_numeric_conflict():
    result = verify_answer(
        "Refunds are processed within 7 business days.",
        "Refunds are processed within 2 business days.",
    )
    assert len(result) == 1
    assert result[0]["verdict"] == NOT_SUPPORTED
    assert "2" in result[0]["explanation"]
    assert "7" in result[0]["explanation"]


def test_unsupported_claim_immediacy_conflict():
    result = verify_answer(
        "Refunds are processed within 7 business days.",
        "Refunds are processed immediately.",
    )
    assert len(result) == 1
    assert result[0]["verdict"] == NOT_SUPPORTED
    assert "immediately" in result[0]["explanation"].lower()


def test_unsupported_claim_negation_conflict():
    result = verify_answer(
        "Shipping fees are non-refundable.",
        "Shipping fees are refunded in full.",
    )
    assert len(result) == 1
    assert result[0]["verdict"] == NOT_SUPPORTED
    assert "negation" in result[0]["explanation"].lower()


def test_unsupported_claim_without_vs_must():
    result = verify_answer(
        "Customers must provide the original receipt.",
        "Customers can return items without a receipt.",
    )
    assert len(result) == 1
    assert result[0]["verdict"] == NOT_SUPPORTED
    assert "negation" in result[0]["explanation"].lower()


def test_unsupported_claim_unrelated_topic():
    result = verify_answer(
        "Our company offers a 30-day return policy.",
        "All laptops come with a lifetime accidental damage warranty.",
    )
    assert len(result) == 1
    assert result[0]["verdict"] == NOT_SUPPORTED


def test_partially_supported_single_claim_with_extra_detail():
    result = verify_answer(
        "Our company offers a 30-day return policy.",
        "Customers can return products within 30 days with free return shipping.",
    )
    assert len(result) == 1
    assert result[0]["verdict"] == PARTIALLY_SUPPORTED
    assert "unverified" in result[0]["explanation"].lower()


def test_partially_supported_single_claim_with_extra_qualifier():
    result = verify_answer(
        "Our company offers a 30-day return policy.",
        "Customers can always return products within 30 days.",
    )
    assert len(result) == 1
    assert result[0]["verdict"] == PARTIALLY_SUPPORTED
    assert "always" in result[0]["explanation"].lower()


def test_conflict_detected_even_if_another_sentence_matches():
    reference = (
        "Refunds are available for eligible items. "
        "Refunds are processed within 7 business days."
    )
    answer = "Refunds are processed within 2 business days."
    result = verify_answer(reference, answer)
    assert len(result) == 1
    assert result[0]["verdict"] == NOT_SUPPORTED


def test_empty_reference_marks_claims_not_supported():
    result = verify_answer("", "Customers get 30 days to return items.")
    assert len(result) == 1
    assert result[0]["verdict"] == NOT_SUPPORTED
    assert "no reference" in result[0]["explanation"].lower()


def test_empty_answer_returns_empty_list():
    assert verify_answer("Our company offers a 30-day return policy.", "   ") == []


# --- Overall verdict aggregation ---


@pytest.mark.parametrize(
    ("verdicts", "expected"),
    [
        ([], NOT_SUPPORTED),
        ([SUPPORTED, SUPPORTED], SUPPORTED),
        ([NOT_SUPPORTED, NOT_SUPPORTED], NOT_SUPPORTED),
        ([SUPPORTED, NOT_SUPPORTED], PARTIALLY_SUPPORTED),
        ([SUPPORTED, PARTIALLY_SUPPORTED], PARTIALLY_SUPPORTED),
        ([PARTIALLY_SUPPORTED], PARTIALLY_SUPPORTED),
    ],
)
def test_summarize_verdicts(verdicts, expected):
    items = [{"claim": "c", "verdict": v, "explanation": "e"} for v in verdicts]
    assert summarize_verdicts(items) == expected


# --- Result contract & example cases ---


@pytest.mark.parametrize("case", _load_examples(), ids=lambda c: c["name"])
def test_example_cases(case):
    report = check_answer(case["reference"], case["answer"])
    assert report["overall_verdict"] == case["expected_verdict"]
    assert report["claims"]
    for item in report["claims"]:
        assert {"claim", "verdict", "explanation"} <= item.keys()
        assert item["claim"].strip()
        assert item["verdict"] in VALID_VERDICTS
        assert item["explanation"].strip()
