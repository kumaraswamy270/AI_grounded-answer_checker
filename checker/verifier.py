"""Deterministic claim verification against a reference policy document.

Uses rule-based text normalization, sentence/clause splitting, token coverage
scoring, and explicit numeric/negation/immediacy conflict checks. This module
does not call external APIs or perform deep semantic reasoning.
"""

from __future__ import annotations

from typing import Any

from checker.text_utils import (
    NEGATION_TERMS,
    Quantity,
    TextFeatures,
    extract_features,
    split_claims,
    split_sentences,
)

SUPPORTED = "SUPPORTED"
NOT_SUPPORTED = "NOT_SUPPORTED"
PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"

SUPPORTED_COVERAGE_THRESHOLD = 0.60
PARTIAL_COVERAGE_THRESHOLD = 0.30
CONFLICT_OVERLAP_THRESHOLD = 0.45
CROSS_SENTENCE_MIN_MATCHES = 2


def _non_numeric_tokens(features: TextFeatures) -> frozenset[str]:
    return frozenset(tok for tok in features.content_tokens if not tok.replace(".", "", 1).isdigit())


def _group_quantities(quantities: tuple[Quantity, ...]) -> dict[str, list[Quantity]]:
    grouped: dict[str, list[Quantity]] = {}
    for qty in quantities:
        grouped.setdefault(qty.unit_group, []).append(qty)
    return grouped


def _quantities_match(claim_qty: Quantity, ref_quantities: tuple[Quantity, ...]) -> bool:
    for ref_qty in ref_quantities:
        if float(claim_qty.value) != float(ref_qty.value):
            continue
        if not claim_qty.unit or not ref_qty.unit:
            return True
        if claim_qty.unit_group == ref_qty.unit_group:
            return True
    return False


def _find_numeric_conflict(claim: TextFeatures, ref: TextFeatures) -> str | None:
    if not claim.quantities or not ref.quantities:
        return None

    claim_words = _non_numeric_tokens(claim)
    ref_words = _non_numeric_tokens(ref)
    shared_words = claim_words & ref_words
    if not claim_words or not ref_words:
        return None

    overlap = len(shared_words) / min(len(claim_words), len(ref_words))
    if len(shared_words) < 1 or (len(shared_words) < 2 and overlap < CONFLICT_OVERLAP_THRESHOLD):
        return None

    ref_by_group = _group_quantities(ref.quantities)
    ref_values = {float(q.value) for q in ref.quantities}

    for c_qty in claim.quantities:
        if c_qty.unit and c_qty.unit_group in ref_by_group:
            matching_group = ref_by_group[c_qty.unit_group]
            if not any(float(c_qty.value) == float(r_qty.value) for r_qty in matching_group):
                ref_display = ", ".join(q.format() for q in matching_group)
                return (
                    f"Numeric conflict: claim states '{c_qty.format()}', "
                    f"while reference states '{ref_display}'. "
                    f"Reference sentence: \"{ref.raw}\""
                )
        elif not c_qty.unit and overlap >= 0.50:
            ref_bare = [q for q in ref.quantities if not q.unit]
            if ref_bare and float(c_qty.value) not in ref_values:
                ref_display = ", ".join(q.format() for q in ref_bare)
                return (
                    f"Numeric conflict: claim states '{c_qty.value}', "
                    f"while reference states '{ref_display}'. "
                    f"Reference sentence: \"{ref.raw}\""
                )

    return None


def _find_immediacy_conflict(claim: TextFeatures, ref: TextFeatures) -> str | None:
    missing_immediacy = claim.immediacy_terms - ref.immediacy_terms
    if not missing_immediacy:
        return None

    time_quantities = [q for q in ref.quantities if q.is_time_unit]
    if not time_quantities:
        return None

    shared_words = _non_numeric_tokens(claim) & _non_numeric_tokens(ref)
    if not shared_words:
        return None

    term = sorted(missing_immediacy)[0]
    ref_timeframe = ", ".join(q.format() for q in time_quantities)
    return (
        f"Timing conflict: claim says '{term}', while reference specifies "
        f"'{ref_timeframe}'. Reference sentence: \"{ref.raw}\""
    )


def _find_negation_conflict(claim: TextFeatures, ref: TextFeatures) -> str | None:
    claim_has_neg = bool(claim.negations)
    ref_has_neg = bool(ref.negations)
    if claim_has_neg == ref_has_neg:
        return None

    claim_core = claim.content_tokens - NEGATION_TERMS
    ref_core = ref.content_tokens - NEGATION_TERMS
    shared_core = claim_core & ref_core
    if not shared_core:
        return None

    overlap = len(shared_core) / min(len(claim_core), len(ref_core))
    without_vs_obligation = (
        "without" in claim.negations and bool(ref.obligations) and len(shared_core) >= 1
    )
    if not without_vs_obligation and (len(shared_core) < 2 or overlap < CONFLICT_OVERLAP_THRESHOLD):
        return None

    if claim_has_neg:
        neg_words = ", ".join(sorted(claim.negations))
        return (
            f"Negation conflict: claim introduces negation ({neg_words}), "
            f"whereas the reference statement is affirmative. "
            f"Reference sentence: \"{ref.raw}\""
        )

    neg_words = ", ".join(sorted(ref.negations))
    return (
        f"Negation conflict: reference uses negation ({neg_words}), "
        f"whereas the claim states the opposite. "
        f"Reference sentence: \"{ref.raw}\""
    )


def _score_sentence(claim: TextFeatures, ref: TextFeatures) -> tuple[float, int]:
    if not claim.content_tokens:
        return 0.0, 0
    matched = claim.content_tokens & ref.content_tokens
    coverage = len(matched) / len(claim.content_tokens)
    qty_bonus = sum(0.15 for qty in claim.quantities if _quantities_match(qty, ref.quantities))
    return coverage + qty_bonus, len(matched)


def _format_token_list(tokens: frozenset[str] | set[str]) -> str:
    return ", ".join(sorted(tokens))


def _verify_single_claim(
    claim_text: str,
    reference_sentences: list[TextFeatures],
) -> dict[str, Any]:
    claim = extract_features(claim_text)
    if not claim.content_tokens:
        return {
            "claim": claim_text,
            "verdict": NOT_SUPPORTED,
            "explanation": "Claim contains no verifiable content terms.",
        }

    # Check explicit contradictions across all reference sentences first so a
    # conflicting detail in another sentence is never masked by a lexical match.
    for ref in reference_sentences:
        for check in (_find_numeric_conflict, _find_immediacy_conflict, _find_negation_conflict):
            conflict = check(claim, ref)
            if conflict is not None:
                return {
                    "claim": claim_text,
                    "verdict": NOT_SUPPORTED,
                    "explanation": conflict,
                }

    ranked = sorted(
        reference_sentences,
        key=lambda ref: _score_sentence(claim, ref),
        reverse=True,
    )
    best_ref = ranked[0]
    best_matched = set(claim.content_tokens & best_ref.content_tokens)
    best_coverage = len(best_matched) / len(claim.content_tokens)

    supporting_refs = [best_ref]
    combined_matched = set(best_matched)
    combined_quantities = list(best_ref.quantities)

    # Combine additional reference sentences only when they share meaningful overlap.
    if best_coverage < SUPPORTED_COVERAGE_THRESHOLD:
        for ref in ranked[1:]:
            overlap_tokens = claim.content_tokens & ref.content_tokens
            if len(overlap_tokens) >= CROSS_SENTENCE_MIN_MATCHES:
                new_tokens = overlap_tokens - combined_matched
                if new_tokens:
                    supporting_refs.append(ref)
                    combined_matched.update(overlap_tokens)
                    combined_quantities.extend(ref.quantities)

    coverage = len(combined_matched) / len(claim.content_tokens)
    missing_tokens = set(claim.content_tokens - combined_matched)
    unmatched_quantities = [
        qty for qty in claim.quantities if not _quantities_match(qty, tuple(combined_quantities))
    ]
    ref_qualifiers = set().union(*(ref.qualifiers for ref in supporting_refs))
    unsupported_qualifiers = set(claim.qualifiers - ref_qualifiers)

    if len(supporting_refs) == 1:
        evidence_text = f"Reference sentence: \"{best_ref.raw}\""
    else:
        quoted = " | ".join(f"\"{ref.raw}\"" for ref in supporting_refs)
        evidence_text = f"Combined reference sentences: {quoted}"

    if coverage >= SUPPORTED_COVERAGE_THRESHOLD:
        if unmatched_quantities:
            qty_list = ", ".join(q.format() for q in unmatched_quantities)
            return {
                "claim": claim_text,
                "verdict": PARTIALLY_SUPPORTED,
                "explanation": (
                    f"Matched terms ({_format_token_list(combined_matched)}), "
                    f"but numeric detail(s) ({qty_list}) were not found in the reference. "
                    f"{evidence_text}"
                ),
            }
        if unsupported_qualifiers:
            return {
                "claim": claim_text,
                "verdict": PARTIALLY_SUPPORTED,
                "explanation": (
                    f"Core terms matched ({_format_token_list(combined_matched)}), "
                    f"but qualifier(s) ({_format_token_list(unsupported_qualifiers)}) "
                    f"are not stated in the reference. {evidence_text}"
                ),
            }
        return {
            "claim": claim_text,
            "verdict": SUPPORTED,
            "explanation": (
                f"Supported by key term coverage ({coverage:.0%}; matched: "
                f"{_format_token_list(combined_matched)}). {evidence_text}"
            ),
        }

    if coverage >= PARTIAL_COVERAGE_THRESHOLD and combined_matched:
        return {
            "claim": claim_text,
            "verdict": PARTIALLY_SUPPORTED,
            "explanation": (
                f"Partial overlap ({coverage:.0%}). Matched: "
                f"{_format_token_list(combined_matched)}; unverified: "
                f"{_format_token_list(missing_tokens)}. {evidence_text}"
            ),
        }

    if combined_matched:
        return {
            "claim": claim_text,
            "verdict": NOT_SUPPORTED,
            "explanation": (
                f"Insufficient support ({coverage:.0%} coverage). Only matched: "
                f"{_format_token_list(combined_matched)}; missing: "
                f"{_format_token_list(missing_tokens)}. Closest reference: \"{best_ref.raw}\""
            ),
        }

    return {
        "claim": claim_text,
        "verdict": NOT_SUPPORTED,
        "explanation": "No matching evidence was found in the reference document.",
    }


def verify_answer(reference_text: str, answer_text: str) -> list[dict[str, Any]]:
    """Verify every claim in answer_text against reference_text.

    Returns a list of dicts, each containing:
        - "claim": extracted claim string
        - "verdict": "SUPPORTED", "NOT_SUPPORTED", or "PARTIALLY_SUPPORTED"
        - "explanation": human-readable rationale for the verdict
    """
    claims = split_claims(answer_text)
    if not claims:
        return []

    ref_sentences = [extract_features(s) for s in split_sentences(reference_text)]
    if not ref_sentences:
        return [
            {
                "claim": claim,
                "verdict": NOT_SUPPORTED,
                "explanation": "No reference document was provided.",
            }
            for claim in claims
        ]

    return [_verify_single_claim(claim, ref_sentences) for claim in claims]


def summarize_verdicts(results: list[dict[str, Any]]) -> str:
    """Aggregate per-claim verdicts into one overall answer-level verdict."""
    if not results:
        return NOT_SUPPORTED

    verdicts = {item["verdict"] for item in results}
    if verdicts == {SUPPORTED}:
        return SUPPORTED
    if verdicts == {NOT_SUPPORTED}:
        return NOT_SUPPORTED
    return PARTIALLY_SUPPORTED


def check_answer(reference_text: str, answer_text: str) -> dict[str, Any]:
    """Run verification and return both overall and per-claim results."""
    claims = verify_answer(reference_text, answer_text)
    return {
        "overall_verdict": summarize_verdicts(claims),
        "claims": claims,
    }
