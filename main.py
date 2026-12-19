"""Command-line entry point for Grounded Answer Checker."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from checker.verifier import check_answer

DEFAULT_EXAMPLES_PATH = Path(__file__).parent / "examples" / "test_cases.json"


def _print_report(reference: str, answer: str, title: str | None = None) -> str:
    if title:
        print(f"\n=== {title} ===")
        print(f"Reference: {reference}")
        print(f"Answer:    {answer}")

    report = check_answer(reference, answer)
    claims = report["claims"]
    overall = report["overall_verdict"]

    if not claims:
        print("\nNo claims found in the provided answer.")
    else:
        for index, item in enumerate(claims, start=1):
            print(f"\nClaim {index}: {item['claim']}")
            print(f"Verdict: {item['verdict']}")
            print(f"Explanation: {item['explanation']}")

    print(f"\nOverall Verdict: {overall}")
    return overall


def _run_examples(examples_path: Path) -> int:
    data = json.loads(examples_path.read_text(encoding="utf-8"))
    mismatches = 0

    for case in data:
        expected = case.get("expected_verdict")
        title = case.get("name", "example")
        actual = _print_report(case["reference"], case["answer"], title=title)
        if expected:
            status = "PASS" if actual == expected else "FAIL"
            print(f"Expected: {expected} [{status}]")
            if actual != expected:
                mismatches += 1

    return 1 if mismatches else 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check whether claims in an AI-generated answer are grounded in a reference document."
    )
    parser.add_argument(
        "--examples",
        action="store_true",
        help="Run the example test cases from examples/test_cases.json.",
    )
    parser.add_argument(
        "--examples-file",
        type=Path,
        default=DEFAULT_EXAMPLES_PATH,
        help="Path to a JSON file containing example test cases.",
    )
    parser.add_argument(
        "--reference",
        type=str,
        help="Reference policy text (inline).",
    )
    parser.add_argument(
        "--answer",
        type=str,
        help="AI-generated answer text (inline).",
    )
    parser.add_argument(
        "--reference-file",
        type=Path,
        help="Path to a text file containing the reference policy document.",
    )
    parser.add_argument(
        "--answer-file",
        type=Path,
        help="Path to a text file containing the AI-generated answer.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output JSON instead of formatted text (single check mode).",
    )
    return parser


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    if args.examples:
        return _run_examples(args.examples_file)

    reference = args.reference
    answer = args.answer

    if args.reference_file is not None:
        reference = args.reference_file.read_text(encoding="utf-8")
    if args.answer_file is not None:
        answer = args.answer_file.read_text(encoding="utf-8")

    if reference is None and answer is None:
        reference = input("Paste reference document: ").strip()
        answer = input("Paste AI answer: ").strip()
    elif reference is None or answer is None:
        parser.error("Provide both reference and answer (inline or via file).")

    if args.json:
        print(json.dumps(check_answer(reference, answer), indent=2))
        return 0

    _print_report(reference, answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
