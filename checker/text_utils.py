"""Deterministic text normalization, claim splitting, and cue extraction utilities."""

from __future__ import annotations

import re
from dataclasses import dataclass

# Common English function words excluded from content-token overlap scoring.
# Negations, absolutes, and obligation terms are intentionally kept out so they
# remain visible for conflict and qualifier checks.
STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "to",
        "of",
        "in",
        "for",
        "on",
        "with",
        "at",
        "by",
        "from",
        "as",
        "into",
        "through",
        "within",
        "about",
        "over",
        "under",
        "after",
        "before",
        "during",
        "between",
        "that",
        "this",
        "these",
        "those",
        "it",
        "its",
        "they",
        "them",
        "their",
        "our",
        "your",
        "my",
        "we",
        "you",
        "i",
        "he",
        "she",
        "can",
        "could",
        "may",
        "might",
        "shall",
        "should",
        "will",
        "would",
        "do",
        "does",
        "did",
        "have",
        "has",
        "had",
        "and",
        "or",
        "but",
        "if",
        "then",
        "than",
        "so",
        "also",
        "even",
        "very",
        "just",
        "any",
        "some",
        "such",
        "here",
        "there",
        "when",
        "where",
        "while",
        "who",
        "what",
        "which",
        "how",
        "up",
        "out",
    }
)

NEGATION_TERMS: frozenset[str] = frozenset(
    {
        "no",
        "not",
        "never",
        "none",
        "without",
        "cannot",
        "unable",
        "prohibit",
        "forbid",
        "exclude",
        "ineligible",
        "nonrefundable",
    }
)

IMMEDIACY_TERMS: frozenset[str] = frozenset(
    {
        "instant",
        "instantly",
        "immediate",
        "immediately",
    }
)

STRONG_QUALIFIERS: frozenset[str] = frozenset(
    {
        "always",
        "never",
        "instant",
        "instantly",
        "immediate",
        "immediately",
        "guarantee",
        "guaranteed",
        "unlimited",
        "free",
        "all",
        "every",
        "only",
    }
)

OBLIGATION_TERMS: frozenset[str] = frozenset(
    {
        "must",
        "require",
        "need",
        "mandatory",
    }
)

_CONTRACTIONS: tuple[tuple[str, str], ...] = (
    (r"\bcan't\b", "cannot"),
    (r"\bcannot\b", "cannot"),
    (r"\bwon't\b", "will not"),
    (r"\bdon't\b", "do not"),
    (r"\bdoesn't\b", "does not"),
    (r"\bdidn't\b", "did not"),
    (r"\bisn't\b", "is not"),
    (r"\baren't\b", "are not"),
    (r"\bwasn't\b", "was not"),
    (r"\bweren't\b", "were not"),
    (r"\bhasn't\b", "has not"),
    (r"\bhaven't\b", "have not"),
    (r"\bhadn't\b", "had not"),
    (r"\bcouldn't\b", "could not"),
    (r"\bwouldn't\b", "would not"),
    (r"\bshouldn't\b", "should not"),
    (r"\bmustn't\b", "must not"),
    (r"\bno\s+longer\b", "not"),
)

_ABBREVIATIONS: tuple[str, ...] = (
    "e.g.",
    "i.e.",
    "etc.",
    "vs.",
    "mr.",
    "mrs.",
    "ms.",
    "dr.",
    "u.s.",
    "u.k.",
    "no.",
)

_UNIT_MAP: dict[str, str] = {
    "day": "day",
    "days": "day",
    "business day": "business day",
    "business days": "business day",
    "working day": "working day",
    "working days": "working day",
    "week": "week",
    "weeks": "week",
    "month": "month",
    "months": "month",
    "year": "year",
    "years": "year",
    "hour": "hour",
    "hours": "hour",
    "minute": "minute",
    "minutes": "minute",
    "min": "minute",
    "mins": "minute",
    "second": "second",
    "seconds": "second",
    "sec": "second",
    "secs": "second",
    "percent": "percent",
    "%": "percent",
    "dollar": "dollar",
    "dollars": "dollar",
    "usd": "dollar",
}

_TIME_UNITS: frozenset[str] = frozenset(
    {
        "day",
        "business day",
        "working day",
        "week",
        "month",
        "year",
        "hour",
        "minute",
        "second",
    }
)

_UNIT_COMPATIBILITY: dict[str, str] = {
    "day": "day",
    "business day": "day",
    "working day": "day",
}

_QUANTITY_RE = re.compile(
    r"(?:\$\s*(\d+(?:\.\d+)?))|"
    r"\b(\d+(?:\.\d+)?)\s*"
    r"(business\s+days?|working\s+days?|days?|weeks?|months?|years?|"
    r"hours?|minutes?|mins?|seconds?|secs?|percent|%|dollars?|usd)?\b"
)

_CLAUSE_SPLIT_RE = re.compile(
    r"\s*,\s+(?=(?:but|however|while)\b)",
    flags=re.IGNORECASE,
)

_LEADING_CONJUNCTION_RE = re.compile(
    r"^(?:but|however|while)\s+",
    flags=re.IGNORECASE,
)

_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*•]+|\d+[.)])\s+")


@dataclass(frozen=True)
class Quantity:
    """Numeric value paired with an optional normalized unit."""

    value: str
    unit: str

    @property
    def is_time_unit(self) -> bool:
        return self.unit in _TIME_UNITS

    @property
    def unit_group(self) -> str:
        return _UNIT_COMPATIBILITY.get(self.unit, self.unit)

    def format(self) -> str:
        if not self.unit:
            return self.value
        if self.unit == "percent":
            return f"{self.value}%"
        if self.unit == "dollar":
            return f"${self.value}"
        suffix = self.unit if self.value in {"1", "1.0"} else f"{self.unit}s"
        return f"{self.value} {suffix}"


@dataclass(frozen=True)
class TextFeatures:
    """Normalized representation and extracted cues for a sentence or claim."""

    raw: str
    normalized: str
    content_tokens: frozenset[str]
    all_tokens: frozenset[str]
    quantities: tuple[Quantity, ...]
    negations: frozenset[str]
    qualifiers: frozenset[str]
    immediacy_terms: frozenset[str]
    obligations: frozenset[str]


def normalize_text(text: str) -> str:
    """Lowercase text, expand contractions, and split hyphenated terms."""
    cleaned = text.lower().replace("\u2019", "'").replace("\u2018", "'")
    cleaned = cleaned.replace("\u2013", "-").replace("\u2014", "-")
    for pattern, replacement in _CONTRACTIONS:
        cleaned = re.sub(pattern, replacement, cleaned)
    # Keep "non-refundable" joined so it stays recognizable as a negation term.
    cleaned = re.sub(r"\bnon-([a-z]+)\b", r"non\1", cleaned)
    cleaned = cleaned.replace("-", " ")
    cleaned = re.sub(r"['`]s\b", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def stem_token(token: str) -> str:
    """Apply conservative rule-based suffix normalization."""
    if not token or token.isdigit() or re.fullmatch(r"\d+\.\d+", token):
        return token
    if len(token) <= 3:
        return token
    if token in NEGATION_TERMS or token in IMMEDIACY_TERMS:
        return token
    if token in {"business", "always", "unless", "across", "express", "less"}:
        return token

    word = token
    if word.endswith("ies") and len(word) > 4:
        word = f"{word[:-3]}y"
    elif word.endswith("ing") and len(word) > 5:
        base = word[:-3]
        if len(base) >= 3 and base[-1] == base[-2] and base[-1] not in "lsz":
            base = base[:-1]
        word = base
    elif word.endswith("ed") and len(word) > 4:
        base = word[:-2]
        if len(base) >= 3 and base[-1] == base[-2] and base[-1] not in "lsz":
            base = base[:-1]
        word = base
    elif word.endswith("es") and len(word) > 4 and word[:-2].endswith(
        ("s", "sh", "ch", "x", "z")
    ):
        word = word[:-2]
    elif word.endswith("s") and not word.endswith(("ss", "us", "is")) and len(word) > 3:
        word = word[:-1]

    # Align silent-e verb/noun pairs such as "provide"/"provided" and "require"/"required".
    if word.endswith("e") and len(word) > 4 and word[-2] in "vrcgd":
        word = word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    """Return normalized word and numeric tokens from text."""
    normalized = normalize_text(text)
    raw_tokens = re.findall(r"\d+(?:\.\d+)?|[a-z]+", normalized)
    return [stem_token(tok) for tok in raw_tokens]


def extract_quantities(text: str) -> tuple[Quantity, ...]:
    """Extract numeric values with optional normalized units."""
    normalized = normalize_text(text)
    quantities: list[Quantity] = []
    seen: set[Quantity] = set()

    for match in _QUANTITY_RE.finditer(normalized):
        dollar_value, num_value, raw_unit = match.groups()
        if dollar_value is not None:
            qty = Quantity(value=dollar_value, unit="dollar")
        else:
            unit_key = re.sub(r"\s+", " ", raw_unit).strip() if raw_unit else ""
            qty = Quantity(value=num_value, unit=_UNIT_MAP.get(unit_key, ""))

        if qty not in seen:
            seen.add(qty)
            quantities.append(qty)

    return tuple(quantities)


def extract_features(text: str) -> TextFeatures:
    """Compute normalized tokens and deterministic cues for a piece of text."""
    normalized = normalize_text(text)
    raw_words = re.findall(r"\d+(?:\.\d+)?|[a-z]+", normalized)
    stemmed_words = [stem_token(tok) for tok in raw_words]

    all_tokens = frozenset(stemmed_words)
    content_tokens = frozenset(
        stem_token(raw)
        for raw in raw_words
        if raw not in STOPWORDS and stem_token(raw) not in STOPWORDS
    )
    negations = frozenset(tok for tok in all_tokens if tok in NEGATION_TERMS)
    # Keep raw qualifier forms (e.g. "instantly", "always") as well as stems.
    raw_set = frozenset(raw_words)
    qualifiers = frozenset(
        term for term in STRONG_QUALIFIERS if term in all_tokens or term in raw_set
    )
    immediacy_terms = frozenset(
        term for term in IMMEDIACY_TERMS if term in all_tokens or term in raw_set
    )
    obligations = frozenset(tok for tok in all_tokens if tok in OBLIGATION_TERMS)

    return TextFeatures(
        raw=text.strip(),
        normalized=normalized,
        content_tokens=content_tokens,
        all_tokens=all_tokens,
        quantities=extract_quantities(text),
        negations=negations,
        qualifiers=qualifiers,
        immediacy_terms=immediacy_terms,
        obligations=obligations,
    )


def _protect_abbreviations(text: str) -> str:
    """Temporarily replace periods inside common abbreviations with a sentinel."""
    protected = text
    for abbr in _ABBREVIATIONS:
        escaped = re.escape(abbr)
        protected = re.sub(
            rf"\b{escaped}",
            lambda m: m.group(0).replace(".", "<DOT>"),
            protected,
            flags=re.IGNORECASE,
        )
    return protected


def split_sentences(text: str) -> list[str]:
    """Split text into trimmed sentences while preserving decimals and abbreviations."""
    if not text or not text.strip():
        return []

    sentences: list[str] = []
    for line in text.splitlines():
        cleaned_line = _BULLET_PREFIX_RE.sub("", line).strip()
        if not cleaned_line:
            continue

        protected = _protect_abbreviations(cleaned_line)
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])", protected)
        for part in parts:
            restored = part.replace("<DOT>", ".").strip()
            if restored:
                sentences.append(restored)

    return sentences


def _is_standalone_clause(text: str, min_content_tokens: int = 3) -> bool:
    """Return True when a candidate clause looks substantive enough to stand alone."""
    features = extract_features(text)
    return len(features.content_tokens) >= min_content_tokens


def split_claims(answer_text: str) -> list[str]:
    """Break an AI-generated answer into individual claim strings.

    First splits on sentence boundaries, then splits on semicolons (when both
    sides have at least 2 content tokens) and conservatively splits on explicit
    contrast clauses (', but', ', however', ', while') when both halves have at
    least 3 content tokens.
    """
    claims: list[str] = []
    for sentence in split_sentences(answer_text):
        semi_parts = [p.strip() for p in re.split(r"\s*;\s*", sentence) if p.strip()]
        if len(semi_parts) > 1 and all(_is_standalone_clause(p, 2) for p in semi_parts):
            candidates = semi_parts
        else:
            candidates = [sentence]

        for candidate in candidates:
            parts = [p.strip() for p in _CLAUSE_SPLIT_RE.split(candidate) if p.strip()]
            if len(parts) > 1 and all(_is_standalone_clause(p, 3) for p in parts):
                for part in parts:
                    cleaned = _LEADING_CONJUNCTION_RE.sub("", part).strip()
                    if cleaned:
                        claims.append(cleaned[0].upper() + cleaned[1:])
            else:
                cleaned = _LEADING_CONJUNCTION_RE.sub("", candidate).strip()
                if cleaned:
                    claims.append(cleaned[0].upper() + cleaned[1:])

    return claims
