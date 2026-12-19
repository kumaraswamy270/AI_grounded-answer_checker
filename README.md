# Grounded Answer Checker

A small, deterministic Python tool that checks whether claims in an AI-generated answer are grounded in a reference policy document. It uses **only the Python standard library** at runtime (no paid APIs, no external AI APIs, no model downloads), with `pytest` for automated testing.

## Features

- Splits an AI-generated answer into individual claims (sentences, bullet lines, and conservative contrast clauses).
- Normalizes text (lowercasing, contraction expansion, hyphen splitting such as `30-day` -> `30 day`, light suffix normalization, and stopword removal).
- Compares every claim against the reference document using deterministic checks:
  - **Numeric conflicts** (e.g., `2 business days` vs. `7 business days`)
  - **Immediacy vs. timeframe conflicts** (e.g., `immediately` vs. `7 business days`)
  - **Negation / obligation conflicts** (e.g., `non-refundable` vs. `refunded`, `without a receipt` vs. `must provide the original receipt`)
  - **Key-term coverage & unsupported qualifiers** (including cross-sentence evidence matching)
- Returns one of three verdicts with a human-readable explanation for every claim, plus an overall answer verdict:
  - `SUPPORTED`
  - `NOT_SUPPORTED`
  - `PARTIALLY_SUPPORTED`

## Project Structure

```text
grounded-answer-checker/
├── checker/
│   ├── __init__.py
│   ├── text_utils.py      # Normalization, stemming, claim splitting, cue extraction
│   └── verifier.py        # Claim verification logic and verdict aggregation
├── examples/
│   └── test_cases.json    # Three example cases (supported, unsupported, partially supported)
├── tests/
│   └── test_verifier.py   # Automated pytest test suite
├── main.py                # CLI entry point
├── web.py                 # Zero-dependency local web UI (stdlib http.server)
├── pyproject.toml         # Pytest configuration
├── requirements.txt       # Test dependency only (pytest)
└── README.md
```

## Installation

Requires Python 3.10+.

```bash
python -m venv .venv
```

Activate the virtual environment:

- **Windows (PowerShell):** `.venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source .venv/bin/activate`

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Web UI (recommended for interactive testing)

```bash
python web.py
```

Then open `http://127.0.0.1:8000` in your browser. Paste a reference policy document and an AI answer, or click one of the example buttons to run instantly.

### Run the bundled examples (CLI)

```bash
python main.py --examples
```

### Interactive mode

```bash
python main.py
```

Paste the reference policy document and the AI answer when prompted.

### Inline or file-based check

```bash
python main.py --reference "Refunds are processed within 7 business days." --answer "Refunds are processed within 2 business days."
```

```bash
python main.py --reference-file policy.txt --answer-file answer.txt --json
```

### Programmatic API

```python
from checker import check_answer, verify_answer

reference = "Our company offers a 30-day return policy. Customers must provide the original receipt."
answer = "Customers can return products within 30 days. Refunds are always instant."

# Per-claim list of dicts: [{"claim", "verdict", "explanation"}, ...]
claim_results = verify_answer(reference, answer)

# Combined report: {"overall_verdict": "PARTIALLY_SUPPORTED", "claims": [...]}
report = check_answer(reference, answer)
```

## Example Test Cases

Included in [examples/test_cases.json](examples/test_cases.json):

1. **`fully_supported`** (`SUPPORTED`): All claims align with the policy wording (including `30-day` vs. `30 days`).
2. **`unsupported`** (`NOT_SUPPORTED`): Claims contradict the reference via a numeric mismatch (`2` vs. `7 business days`) and a negation conflict (`refunded` vs. `non-refundable`).
3. **`partially_supported`** (`PARTIALLY_SUPPORTED`): Mixes one supported claim (`30 days`) with one unsupported claim (`always instant`).

## Running Tests

```bash
pytest
```

## How It Works

1. **Claim splitting (`split_claims`)**: Splits the answer on sentence boundaries and bullet points while preserving abbreviations (e.g., `e.g.`) and decimals (e.g., `$4.50`). Compound clauses separated by `;`, `, but`, `, however`, or `, while` are split when both halves look substantive.
2. **Feature extraction (`extract_features`)**: Produces normalized content tokens, numeric quantities with normalized units, negation terms, strong qualifiers (`always`, `only`, `free`, `guaranteed`, etc.), immediacy words, and obligation terms.
3. **Conflict checks (checked first across all reference sentences)**: Detects mismatched numbers in compatible units, immediacy claims against explicit timeframes, and negation parity mismatches on overlapping sentences. Any explicit conflict returns `NOT_SUPPORTED`.
4. **Coverage scoring**: Scores each claim against the best-matching reference sentence (and combines additional relevant sentences when needed).
   - Coverage `>= 60%` with matched quantities and no unsupported strong qualifiers -> `SUPPORTED`
   - Coverage `>= 60%` with an unmatched quantity or unsupported qualifier -> `PARTIALLY_SUPPORTED`
   - Coverage `30%–59%` -> `PARTIALLY_SUPPORTED`
   - Coverage `< 30%` -> `NOT_SUPPORTED`
5. **Overall rollup (`summarize_verdicts`)**: All `SUPPORTED` -> `SUPPORTED`; all `NOT_SUPPORTED` -> `NOT_SUPPORTED`; any mix or `PARTIALLY_SUPPORTED` -> `PARTIALLY_SUPPORTED`.

## Limitations

Deterministic text matching is transparent, fast, and reproducible, **not** true semantic understanding. Known limitations include:

- **Paraphrases and synonyms**: Equivalent phrasing using different words (e.g., *"no charge"* vs. *"free"*, *"shipped back"* vs. *"returned"*) may score low and be marked `PARTIALLY_SUPPORTED` or `NOT_SUPPORTED`.
- **Subtle contradictions and entailment**: Logical conflicts without explicit numeric, immediacy, or negation differences (e.g., *"up to 30 days"* vs. *"at least 30 days"*, *"store credit"* vs. *"cash refund"*, *"weekdays only"* vs. *"every day"*) can be missed.
- **Number and unit edge cases**: Written-out numbers (*"seven"* vs. *"7"*), unit conversions (*"2 weeks"* vs. *"14 days"*), or multiple numbers referring to different entities in one sentence are not deeply resolved.
- **Coreference and multi-hop reasoning**: Pronouns (*"it"*, *"they"*, *"this policy"*) and complex claims synthesizing several distant sentences are only approximated.
- **Heuristic clause splitting**: Compound sentence splitting can occasionally over-split or leave two distinct facts combined in one claim.
- **Qualifiers and exceptions**: Conditional language such as *unless*, *except*, *may*, or *typically* can change policy obligations without strongly affecting token overlap.
- **Threshold sensitivity**: Fixed overlap thresholds work well on short policy statements, but can misclassify very short or very verbose claims.
