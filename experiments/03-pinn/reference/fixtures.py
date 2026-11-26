"""Loader and guardrail validator for local provisional beam fixtures (Issue #13).

Per docs/CONVENTIONS.md, these fixtures use an explicitly marked local
provisional format without compatibility guarantees until contracts #3/#5
are established. Do NOT publish as an interoperable manifest.

The loader is fail-closed: strict JSON (no NaN/Infinity constants, no duplicate
keys), exact key sets, typed finite numbers, a closed split enum, unique case IDs,
no two valid cases with the same physical task identity, the exact SI unit vocabulary
and sign convention, validated grid metadata, self-consistency of every case with the
domain validator, and every expected summary re-derived in exact rational arithmetic.
Split separation is a precondition for future evaluation; no training is performed or
implied here.

Physical task identity policy (REV13-R2-2): the Euler-Bernoulli response is fully
determined by (L, EI, q). Two valid cases are duplicates when L, E*I and q agree within
PHYSICAL_IDENTITY_REL_TOL (signed zeros compare equal). Non-determining attributes
(case_id, split, notes, material_tag, width_m, height_m, section_type) are ignored, so
implicit/explicit rectangular declarations, generic_prismatic relabels, +0.0/-0.0 loads,
and E/I trades with the same product cannot hide a duplicate. This is distinct from the
universal dimensionless collapse of all cases onto w_hat(xi), which is a scientific
limitation of the split design, not a duplicate.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

from .euler_bernoulli import BeamSpec, validate_beam_spec
from .grids import validate_grid_config
from .hypotheses import ALL_VIOLATION_CODES, PROVISIONAL_FORMAT_VERSION


DEFAULT_FIXTURE_PATH = (
    Path(__file__).resolve().parent / "data" / "provisional_beam_cases.json"
)

FIXTURE_SPLITS: tuple[str, ...] = ("in_domain", "ood_parametric", "edge_case")

TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {
        "schema_status",
        "format_version",
        "issue",
        "interoperable_manifest",
        "compatibility_guarantee",
        "structural_certification",
        "fabrication_authorized",
        "mdf_applicable",
        "units",
        "sign_convention",
        "default_grids",
        "valid_cases",
        "blocked_cases",
    }
)

_SPEC_REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        "case_id",
        "material_tag",
        "length_m",
        "width_m",
        "height_m",
        "moment_of_inertia_m4",
        "youngs_modulus_pa",
        "distributed_load_n_per_m",
    }
)
_SPEC_OPTIONAL_KEYS: frozenset[str] = frozenset({"notes", "section_type"})

EXPECTED_SUMMARY_KEYS: frozenset[str] = frozenset(
    {
        "deflection_scale_m",
        "max_deflection_m",
        "quarter_span_deflection_m",
        "end_slope_rad",
        "max_bending_moment_nm",
        "support_reaction_n",
        "midspan_curvature_inv_m",
        "strain_energy_j",
    }
)

# Exact SI vocabulary: the numeric fields are read as SI, so any other label is rejected.
FIXTURE_SI_UNITS: Mapping[str, str] = {
    "length": "m",
    "youngs_modulus": "Pa",
    "moment_of_inertia": "m^4",
    "distributed_load": "N/m",
    "deflection": "m",
    "slope": "rad",
    "curvature": "m^-1",
    "bending_moment": "N*m",
    "shear_force": "N",
    "strain_energy": "J",
}
FIXTURE_SIGN_CONVENTION = (
    "positive distributed_load_n_per_m downward; positive deflection_m downward"
)

# Relative tolerance for physical task identity (L, EI, q) between valid cases.
PHYSICAL_IDENTITY_REL_TOL = 1e-12
# Relative tolerance between a fixture expectation and its exact rational value.
EXPECTED_SUMMARY_REL_TOL = 1e-12

VALID_CASE_KEYS_REQUIRED = _SPEC_REQUIRED_KEYS | {"split", "expected"}
BLOCKED_CASE_KEYS_REQUIRED = _SPEC_REQUIRED_KEYS | {"expected_violation_codes"}


@dataclass(frozen=True)
class ValidCaseFixture:
    """Provisional valid benchmark case paired with expected analytical summaries."""

    spec: BeamSpec
    split: str
    expected: Mapping[str, float]
    physical_fingerprint: str = ""


@dataclass(frozen=True)
class BlockedCaseFixture:
    """Provisional negative fixture expected to be BLOCKED by domain guards."""

    spec: BeamSpec
    expected_violation_codes: tuple[str, ...]


@dataclass(frozen=True)
class ProvisionalFixtureBundle:
    """Loaded provisional fixture payload with file SHA-256 and guard metadata."""

    source_path: Path
    sha256: str
    metadata: Mapping[str, Any]
    default_grids: Mapping[str, Any]
    valid_cases: tuple[ValidCaseFixture, ...]
    blocked_cases: tuple[BlockedCaseFixture, ...]


def compute_file_sha256(path: Path = DEFAULT_FIXTURE_PATH) -> str:
    """Compute SHA-256 hex digest of a fixture file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _reject_json_constant(name: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {name!r} is not allowed in fixtures.")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key {key!r} in fixture.")
        obj[key] = value
    return obj


def _parse_strict_json(text: str) -> Any:
    return json.loads(
        text,
        parse_constant=_reject_json_constant,
        object_pairs_hook=_reject_duplicate_keys,
    )


def _require_number(entry: Mapping[str, Any], key: str, *, nullable: bool = False) -> float | None:
    value = entry[key]
    if value is None and nullable:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Field {key!r} must be a finite JSON number (got {value!r}).")
    return float(value)


def _require_str(entry: Mapping[str, Any], key: str, *, allow_empty: bool = False) -> str:
    value = entry[key]
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        raise ValueError(f"Field {key!r} must be a non-empty string (got {value!r}).")
    return value


def _check_keys(entry: Any, required: frozenset[str], label: str) -> None:
    if not isinstance(entry, Mapping):
        raise ValueError(f"{label} must be a JSON object.")
    keys = set(entry)
    missing = required - keys
    unexpected = keys - required - _SPEC_OPTIONAL_KEYS
    if missing or unexpected:
        raise ValueError(
            f"{label} keys mismatch: missing={sorted(missing)}, unexpected={sorted(unexpected)}."
        )


def _spec_from_entry(entry: Mapping[str, Any]) -> BeamSpec:
    section_type = entry.get("section_type")
    if section_type is not None and not isinstance(section_type, str):
        raise ValueError(f"Field 'section_type' must be a string or null (got {section_type!r}).")
    return BeamSpec(
        length_m=_require_number(entry, "length_m"),
        youngs_modulus_pa=_require_number(entry, "youngs_modulus_pa"),
        moment_of_inertia_m4=_require_number(entry, "moment_of_inertia_m4"),
        distributed_load_n_per_m=_require_number(entry, "distributed_load_n_per_m"),
        width_m=_require_number(entry, "width_m", nullable=True),
        height_m=_require_number(entry, "height_m", nullable=True),
        material_tag=_require_str(entry, "material_tag", allow_empty=True),
        case_id=_require_str(entry, "case_id"),
        notes=_require_str(entry, "notes", allow_empty=True) if "notes" in entry else "",
        section_type=section_type,
    )


def _canonical_float(value: float) -> float:
    """float(value) with signed zero collapsed to +0.0."""
    value = float(value)
    return 0.0 if value == 0.0 else value


def physical_parameter_fingerprint(spec: BeamSpec) -> str:
    """SHA-256 of the canonical physical task identity (L, EI, q), format .12e.

    Format .12e keeps 13 significant digits (1 + 12 after the point). Signed zero is
    canonicalized (+0.0 == -0.0). Non-determining attributes (case_id, notes,
    material_tag, width_m, height_m, section_type) are excluded; see the module
    docstring. The hash is a diagnostic label, not an exclusive identity: two
    physically_equivalent specs may hash differently (digit rounding). Duplicate
    detection rejects equal hashes or physically_equivalent pairs, so it never relies
    on the hash alone.
    """

    def canon(value: float) -> str:
        return f"{_canonical_float(value):.12e}"

    payload = {
        "length_m": canon(spec.length_m),
        "flexural_rigidity_nm2": canon(spec.flexural_rigidity_nm2),
        "distributed_load_n_per_m": canon(spec.distributed_load_n_per_m),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def physically_equivalent(a: BeamSpec, b: BeamSpec) -> bool:
    """True if a and b define the same Euler-Bernoulli task: (L, EI, q) within tolerance.

    Pairwise relation only: tolerance-based closeness is not transitive (A ~ B and
    B ~ C do not imply A ~ C), so it must not be used as an equivalence class or key.
    """
    return all(
        math.isclose(
            _canonical_float(x), _canonical_float(y), rel_tol=PHYSICAL_IDENTITY_REL_TOL, abs_tol=0.0
        )
        for x, y in (
            (a.length_m, b.length_m),
            (a.flexural_rigidity_nm2, b.flexural_rigidity_nm2),
            (a.distributed_load_n_per_m, b.distributed_load_n_per_m),
        )
    )


def exact_rational_expected_summaries(spec: BeamSpec) -> dict[str, Fraction]:
    """Expected summaries in exact rational arithmetic from the fixture inputs.

    Independent of EulerBernoulliOracle (no shared code path, no float64 rounding):
    closed-form values from integrating E*I*w'''' = q with w = w'' = 0 at both ends,
    evaluated on Fraction(L), Fraction(E) * Fraction(I) and Fraction(q). Used only to
    verify fixture expectations; the oracle is then tested against the fixture.
    """
    span = Fraction(spec.length_m)
    ei = Fraction(spec.youngs_modulus_pa) * Fraction(spec.moment_of_inertia_m4)
    q = Fraction(spec.distributed_load_n_per_m)
    return {
        "deflection_scale_m": abs(q) * span**4 / ei,
        "max_deflection_m": 5 * q * span**4 / (384 * ei),
        # w(L/4) = q (L/4) (L^3 - 2 L (L/4)^2 + (L/4)^3) / (24 EI) = 57 q L^4 / (6144 EI)
        "quarter_span_deflection_m": 57 * q * span**4 / (6144 * ei),
        "end_slope_rad": q * span**3 / (24 * ei),
        "max_bending_moment_nm": q * span**2 / 8,
        "support_reaction_n": q * span / 2,
        "midspan_curvature_inv_m": -q * span**2 / (8 * ei),
        "strain_energy_j": q * q * span**5 / (240 * ei),
    }


def _verify_expected_summaries(spec: BeamSpec, expected: Mapping[str, float]) -> None:
    for key, exact in exact_rational_expected_summaries(spec).items():
        value = expected[key]
        if exact == 0:
            ok = value == 0.0
        else:
            ok = math.isclose(value, float(exact), rel_tol=EXPECTED_SUMMARY_REL_TOL, abs_tol=0.0)
        if not ok:
            raise ValueError(
                f"Case {spec.case_id!r} expected[{key!r}]={value!r} disagrees with the exact "
                f"rational value {float(exact)!r} (rel_tol={EXPECTED_SUMMARY_REL_TOL:g})."
            )


def _parse_valid_case(item: Any) -> ValidCaseFixture:
    _check_keys(item, VALID_CASE_KEYS_REQUIRED, "valid case")
    spec = _spec_from_entry(item)
    split = item["split"]
    if split not in FIXTURE_SPLITS:
        raise ValueError(
            f"Case {spec.case_id!r} has unknown split {split!r}; expected one of {FIXTURE_SPLITS}."
        )
    expected_raw = item["expected"]
    if not isinstance(expected_raw, Mapping) or set(expected_raw) != EXPECTED_SUMMARY_KEYS:
        raise ValueError(
            f"Case {spec.case_id!r} 'expected' must have exactly keys {sorted(EXPECTED_SUMMARY_KEYS)}."
        )
    expected = {key: _require_number(expected_raw, key) for key in sorted(expected_raw)}
    report = validate_beam_spec(spec)
    if not report.is_valid:
        codes = sorted({v.code for v in report.violations})
        raise ValueError(f"Valid case {spec.case_id!r} is BLOCKED by domain guards: {codes}.")
    _verify_expected_summaries(spec, expected)
    return ValidCaseFixture(
        spec=spec,
        split=split,
        expected=expected,
        physical_fingerprint=physical_parameter_fingerprint(spec),
    )


def _parse_blocked_case(item: Any) -> BlockedCaseFixture:
    _check_keys(item, BLOCKED_CASE_KEYS_REQUIRED, "blocked case")
    spec = _spec_from_entry(item)
    codes_raw = item["expected_violation_codes"]
    if (
        not isinstance(codes_raw, list)
        or not codes_raw
        or not all(isinstance(c, str) and c in ALL_VIOLATION_CODES for c in codes_raw)
        or len(set(codes_raw)) != len(codes_raw)
    ):
        raise ValueError(
            f"Blocked case {spec.case_id!r} expected_violation_codes must be a non-empty list "
            f"of unique known codes (got {codes_raw!r})."
        )
    report = validate_beam_spec(spec)
    observed = {v.code for v in report.violations}
    if report.is_valid or not set(codes_raw).issubset(observed):
        raise ValueError(
            f"Blocked case {spec.case_id!r} does not produce expected codes "
            f"{codes_raw!r} (observed {sorted(observed)})."
        )
    return BlockedCaseFixture(spec=spec, expected_violation_codes=tuple(codes_raw))


def load_provisional_fixtures(
    path: Path = DEFAULT_FIXTURE_PATH,
) -> ProvisionalFixtureBundle:
    """Load and verify provisional fixture metadata and case specifications."""
    raw_bytes = path.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    payload = _parse_strict_json(raw_bytes.decode("utf-8"))

    if not isinstance(payload, Mapping):
        raise ValueError("Fixture top level must be a JSON object.")
    keys = set(payload)
    if keys != TOP_LEVEL_KEYS:
        raise ValueError(
            f"Fixture top-level keys mismatch: missing={sorted(TOP_LEVEL_KEYS - keys)}, "
            f"unexpected={sorted(keys - TOP_LEVEL_KEYS)}."
        )

    # Enforce provisional & safety metadata guardrails.
    if payload.get("schema_status") != "PROVISIONAL_LOCAL_ONLY":
        raise ValueError("Fixture must declare schema_status='PROVISIONAL_LOCAL_ONLY'.")
    if payload.get("format_version") != PROVISIONAL_FORMAT_VERSION:
        raise ValueError(
            f"Unexpected fixture format_version: {payload.get('format_version')!r}."
        )
    if payload.get("issue") != 13 or isinstance(payload.get("issue"), bool):
        raise ValueError("Fixture must declare issue=13.")
    if payload.get("interoperable_manifest") is not False:
        raise ValueError("Provisional fixture must set interoperable_manifest=false.")
    if payload.get("mdf_applicable") is not False:
        raise ValueError("Fixture must set mdf_applicable=false.")
    if payload.get("structural_certification") is not False:
        raise ValueError("Fixture must set structural_certification=false.")
    if payload.get("fabrication_authorized") is not False:
        raise ValueError("Fixture must set fabrication_authorized=false.")
    if not isinstance(payload["units"], Mapping) or dict(payload["units"]) != dict(FIXTURE_SI_UNITS):
        raise ValueError(
            f"Fixture 'units' must be exactly the SI vocabulary {dict(FIXTURE_SI_UNITS)!r} "
            f"(got {payload['units']!r})."
        )
    if payload["sign_convention"] != FIXTURE_SIGN_CONVENTION:
        raise ValueError(
            f"Fixture 'sign_convention' must be exactly {FIXTURE_SIGN_CONVENTION!r}."
        )

    default_grids = validate_grid_config(payload["default_grids"])

    for list_key in ("valid_cases", "blocked_cases"):
        if not isinstance(payload[list_key], list) or not payload[list_key]:
            raise ValueError(f"Fixture {list_key!r} must be a non-empty list.")

    valid_cases = tuple(_parse_valid_case(item) for item in payload["valid_cases"])
    blocked_cases = tuple(_parse_blocked_case(item) for item in payload["blocked_cases"])

    seen_ids: set[str] = set()
    for case in (*valid_cases, *blocked_cases):
        if case.spec.case_id in seen_ids:
            raise ValueError(f"Duplicate case_id {case.spec.case_id!r} in fixture.")
        seen_ids.add(case.spec.case_id)

    for idx, case in enumerate(valid_cases):
        for prior in valid_cases[:idx]:
            if (
                prior.physical_fingerprint == case.physical_fingerprint
                or physically_equivalent(prior.spec, case.spec)
            ):
                raise ValueError(
                    f"Valid cases {prior.spec.case_id!r} ({prior.split}) and "
                    f"{case.spec.case_id!r} ({case.split}) share identical physical parameters "
                    f"(L, EI, q within rel_tol={PHYSICAL_IDENTITY_REL_TOL:g}); "
                    "duplication within or across splits is not allowed."
                )

    metadata = {
        "schema_status": payload["schema_status"],
        "format_version": payload["format_version"],
        "issue": payload["issue"],
        "interoperable_manifest": payload["interoperable_manifest"],
        "compatibility_guarantee": payload["compatibility_guarantee"],
        "structural_certification": payload["structural_certification"],
        "fabrication_authorized": payload["fabrication_authorized"],
        "mdf_applicable": payload["mdf_applicable"],
        "units": payload["units"],
        "sign_convention": payload["sign_convention"],
    }

    return ProvisionalFixtureBundle(
        source_path=path,
        sha256=digest,
        metadata=metadata,
        default_grids=default_grids,
        valid_cases=valid_cases,
        blocked_cases=blocked_cases,
    )
