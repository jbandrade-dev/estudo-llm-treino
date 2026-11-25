"""CLI entry point for the provisional reference nesting validator."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    _REFERENCE_DIR = Path(__file__).resolve().parents[1]
    if str(_REFERENCE_DIR) not in sys.path:
        sys.path.insert(0, str(_REFERENCE_DIR))
    from nesting_validator.contract import load_json_exact
    from nesting_validator.validator import validate_fixture_dict, validate_payload
else:
    from .contract import load_json_exact
    from .validator import validate_fixture_dict, validate_payload


def _check_fixture_expectations(
    fixture: dict[str, Any], report_dict: dict[str, Any]
) -> tuple[bool, list[str]]:
    mismatches: list[str] = []
    if "expected_valid" in fixture:
        if report_dict["is_valid"] != fixture["expected_valid"]:
            mismatches.append(
                f"expected_valid={fixture['expected_valid']} != observed={report_dict['is_valid']}"
            )
    if "expected_error_codes" in fixture:
        expected_codes = sorted(fixture["expected_error_codes"])
        observed_codes = sorted(report_dict["error_codes"])
        if observed_codes != expected_codes:
            mismatches.append(
                f"expected_error_codes={expected_codes} != observed={observed_codes}"
            )
    return len(mismatches) == 0, mismatches


def _cmd_validate(args: argparse.Namespace) -> int:
    problem_raw = load_json_exact(args.problem)
    solution_raw = load_json_exact(args.solution)
    report = validate_payload(problem_raw, solution_raw)
    print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    return 0 if report.is_valid else 1


def _cmd_validate_fixture(args: argparse.Namespace) -> int:
    fixture = load_json_exact(args.fixture)
    report = validate_fixture_dict(fixture)
    report_dict = report.to_dict()
    output: dict[str, Any] = {
        "fixture_id": fixture.get("fixture_id", Path(args.fixture).stem),
        "report": report_dict,
    }
    if args.check_expected:
        ok, mismatches = _check_fixture_expectations(fixture, report_dict)
        output["matches_expected"] = ok
        output["mismatches"] = mismatches
        print(json.dumps(output, indent=2, ensure_ascii=False))
        return 0 if ok else 1
    print(json.dumps(output, indent=2, ensure_ascii=False))
    return 0 if report.is_valid else 1


def _cmd_validate_fixtures(args: argparse.Namespace) -> int:
    fixtures_dir = Path(args.fixtures_dir)
    files = sorted(fixtures_dir.glob("*.json"))
    results: list[dict[str, Any]] = []
    all_ok = True
    for file_path in files:
        fixture = load_json_exact(file_path)
        report = validate_fixture_dict(fixture)
        report_dict = report.to_dict()
        ok, mismatches = _check_fixture_expectations(fixture, report_dict)
        if not ok:
            all_ok = False
        results.append(
            {
                "file": file_path.name,
                "fixture_id": fixture.get("fixture_id", file_path.stem),
                "category": fixture.get("category"),
                "is_valid": report_dict["is_valid"],
                "error_codes": report_dict["error_codes"],
                "matches_expected": ok,
                "mismatches": mismatches,
            }
        )
    summary = {
        "fixtures_dir": str(fixtures_dir),
        "total": len(results),
        "matched_expected": sum(1 for r in results if r["matches_expected"]),
        "all_matched": all_ok,
        "results": results,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if all_ok and len(results) > 0 else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nesting-validator",
        description="Solver-independent geometric validator for provisional nesting fixtures.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Validate standalone problem and solution JSON files.")
    p_val.add_argument("--problem", required=True, help="Path to problem JSON.")
    p_val.add_argument("--solution", required=True, help="Path to solution JSON.")
    p_val.set_defaults(func=_cmd_validate)

    p_fix = sub.add_parser("validate-fixture", help="Validate a single provisional fixture JSON.")
    p_fix.add_argument("fixture", help="Path to provisional fixture JSON.")
    p_fix.add_argument(
        "--check-expected",
        action="store_true",
        help="Exit 0 iff observed validity and error codes match fixture expectations.",
    )
    p_fix.set_defaults(func=_cmd_validate_fixture)

    p_dir = sub.add_parser(
        "validate-fixtures",
        help="Validate all provisional *.json fixtures in a directory against expectations.",
    )
    p_dir.add_argument("fixtures_dir", help="Directory containing provisional fixture JSON files.")
    p_dir.set_defaults(func=_cmd_validate_fixtures)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
