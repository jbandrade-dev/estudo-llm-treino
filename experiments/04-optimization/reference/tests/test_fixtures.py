"""Fixture catalog verification tests for provisional nesting fixtures."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import unittest
from pathlib import Path

REFERENCE_DIR = Path(__file__).resolve().parents[1]
if str(REFERENCE_DIR) not in sys.path:
    sys.path.insert(0, str(REFERENCE_DIR))

from nesting_validator import (
    PROVISIONAL_CONTRACT_VERSION,
    PROVISIONAL_FORMAT_STATUS,
    check_problem_necessary_conditions,
    cli,
    load_json_exact,
    parse_problem,
    validate_fixture_file,
)

FIXTURES_DIR = REFERENCE_DIR / "fixtures"


class TestProvisionalFixtureCatalog(unittest.TestCase):
    """Verify every provisional fixture matches metadata, expectations, and CLI checks."""

    def test_fixture_counts_and_categories(self) -> None:
        files = sorted(FIXTURES_DIR.glob("*.json"))
        self.assertEqual(len(files), 24, f"Expected 24 fixtures, found {len(files)}")

        categories: dict[str, int] = {}
        for path in files:
            data = load_json_exact(path)
            cat = data.get("category")
            categories[cat] = categories.get(cat, 0) + 1

        self.assertEqual(categories.get("feasible"), 5)
        self.assertEqual(categories.get("invalid_solution"), 13)
        self.assertEqual(categories.get("impossible_problem"), 6)

    def test_all_fixtures_have_provisional_markers_and_match_expectations(self) -> None:
        files = sorted(FIXTURES_DIR.glob("*.json"))
        self.assertTrue(files)

        for path in files:
            with self.subTest(fixture=path.name):
                data = load_json_exact(path)
                self.assertEqual(data.get("format_status"), PROVISIONAL_FORMAT_STATUS)
                self.assertEqual(
                    data.get("provisional_schema_version"),
                    PROVISIONAL_CONTRACT_VERSION,
                )
                self.assertIs(data.get("interoperable_manifest"), False)
                self.assertEqual(data.get("fixture_id"), path.stem)

                report = validate_fixture_file(path)
                self.assertEqual(
                    report.is_valid,
                    data["expected_valid"],
                    f"{path.name}: unexpected validity: {report.to_dict()}",
                )
                self.assertEqual(
                    sorted(report.error_codes),
                    sorted(data["expected_error_codes"]),
                    f"{path.name}: unexpected error_codes: {report.to_dict()}",
                )

                category = data.get("category")
                if category == "feasible":
                    self.assertIs(data.get("expected_problem_feasible"), True)
                    problem = parse_problem(data["problem"])
                    self.assertEqual(check_problem_necessary_conditions(problem), [])
                elif category == "impossible_problem":
                    self.assertIs(data.get("expected_problem_feasible"), False)
                    self.assertIs(data.get("expected_valid"), False)
                    problem = parse_problem(data["problem"])
                    nec_codes = sorted({v.code.value for v in check_problem_necessary_conditions(problem)})
                    expected_nec = sorted(data.get("expected_necessary_conditions_codes", []))
                    self.assertEqual(
                        nec_codes,
                        expected_nec,
                        f"{path.name}: necessary conditions mismatch",
                    )

    def test_cli_validate_fixtures_directory_matches_all(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(["validate-fixtures", str(FIXTURES_DIR)])
        self.assertEqual(rc, 0, buf.getvalue())
        summary = json.loads(buf.getvalue())
        self.assertTrue(summary["all_matched"])
        self.assertEqual(summary["total"], 24)
        self.assertEqual(summary["matched_expected"], 24)

    def test_cli_validate_single_fixture_check_expected(self) -> None:
        sample = FIXTURES_DIR / "feasible_01_basic_guillotine_kerf.json"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(["validate-fixture", str(sample), "--check-expected"])
        self.assertEqual(rc, 0, buf.getvalue())
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["matches_expected"])
        self.assertEqual(payload["mismatches"], [])


if __name__ == "__main__":
    unittest.main()
