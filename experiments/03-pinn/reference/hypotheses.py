"""Physical hypotheses, domain validity policies, and scope disclaimers.

Scope: Issue #13 — Euler-Bernoulli simply supported beam analytical oracle
and provisional local physical fixtures (experiments/03-pinn/reference/).

This module declares the physical assumptions required for the Euler-Bernoulli
analytical solution to remain a reliable reference, explicitly blocks
out-of-scope materials (including MDF, particleboard, and wood composites),
and records non-certification / non-fabrication disclaimers.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
import sys
from typing import Mapping


PROVISIONAL_FORMAT_VERSION = "0.1.0-provisional-issue-13"

DEFAULT_MIN_SLENDERNESS_RATIO = 10.0
DEFAULT_MAX_DEFLECTION_TO_SPAN_RATIO = 0.01
DEFAULT_MAX_SLOPE_RAD = 0.05

# Relative tolerance for I == b * h^3 / 12 when a rectangular section is declared/implied.
RECTANGULAR_INERTIA_REL_TOL = 1e-9

# Explicit float64 numerical envelope (REV13-R2-1). Every nonzero magnitude among
# L, E, I, EI, |q|, b, h must lie in [NUMERICAL_ENVELOPE_MIN, NUMERICAL_ENVELOPE_MAX].
# Then every intermediate product used by the oracle and the independent solvers
# (at worst ~|q|^2 * L^5 against 384 * pi^5 * EI) stays within about 1e+-250, far from
# float64 overflow (~1.8e308) and the normal-underflow limit (~2.2e-308): no closed form
# can overflow to inf or silently underflow to a false zero. This is a numerical
# reference envelope, not a claim of physical plausibility.
NUMERICAL_ENVELOPE_MIN = 1e-30
NUMERICAL_ENVELOPE_MAX = 1e30
# Interior query points need x / L >= MIN_INTERIOR_QUERY_XI (or x == 0) so that tiny
# coordinates cannot underflow intermediate products inside the envelope.
MIN_INTERIOR_QUERY_XI = 1e-100

SCOPE_DISCLAIMERS: Mapping[str, object] = {
    "schema_status": "PROVISIONAL_LOCAL_ONLY",
    "format_version": PROVISIONAL_FORMAT_VERSION,
    "interoperable_manifest": False,
    "structural_certification": False,
    "fabrication_authorized": False,
    "mdf_applicable": False,
    "regime_checks_heuristic_only": True,
    "summary": (
        "Research-only analytical reference for an idealized simply supported "
        "Euler-Bernoulli beam in SI units. NOT applicable to MDF, particleboard, "
        "or wood composites (anisotropy, creep, moisture sensitivity, and "
        "non-ideal joints require empirical testing and licensed engineering "
        "review). NOT structural certification and NOT fabrication authorization. "
        "Regime checks (L/h, small deflection/slope) are heuristics of the "
        "mathematical model only: no stress, yield, stability/buckling, strength, "
        "or connection checks are performed, and a VALID status proves none of them."
    ),
}

# Positive (fail-closed) material domain: only these exact tags are admissible.
# They denote idealized isotropic linear-elastic reference materials, not certified
# real-world material grades.
ALLOWED_MATERIAL_TAGS: frozenset[str] = frozenset(
    {
        "isotropic_linear_elastic_reference",
        "isotropic_linear_elastic_steel_reference",
        "isotropic_linear_elastic_aluminum_reference",
    }
)

BLOCKED_MATERIAL_TAGS: frozenset[str] = frozenset(
    {
        "mdf",
        "hdf",
        "mdp",
        "aglomerado",
        "particleboard",
        "chipboard",
        "fiberboard",
        "fibreboard",
        "plywood",
        "compensado",
        "osb",
        "wood",
        "timber",
        "madeira",
        "wood_composite",
        "composite",
        "laminate",
        "laminated",
        "glulam",
        "bamboo",
        "fiber",
        "fibre",
        "frp",
        "polymer",
        "plastic",
        "orthotropic",
        "anisotropic",
        "viscoelastic",
        "nonlinear",
        "creep",
    }
)

# Violations that enforce_physical_regime=False may relax (model-regime heuristics only).
RELAXABLE_REGIME_VIOLATION_CODES: frozenset[str] = frozenset(
    {
        "SLENDERNESS_VIOLATION_TIMOSHENKO_REGIME",
        "SMALL_DEFLECTION_HYPOTHESIS_VIOLATED",
        "SMALL_SLOPE_HYPOTHESIS_VIOLATED",
    }
)

# Violations that are never removable (well-posedness, material domain, numerics, section).
HARD_VIOLATION_CODES: frozenset[str] = frozenset(
    {
        "INVALID_PHYSICAL_PARAMETER",
        "UNSUPPORTED_MATERIAL_NON_ISOTROPIC_CREEP",
        "UNSUPPORTED_MATERIAL_NOT_ALLOWLISTED",
        "NUMERICAL_DOMAIN_VIOLATION",
        "SECTION_GEOMETRY_INCONSISTENT",
        "INVALID_VALIDATION_THRESHOLD",
    }
)

ALL_VIOLATION_CODES: frozenset[str] = HARD_VIOLATION_CODES | RELAXABLE_REGIME_VIOLATION_CODES

SECTION_TYPES: frozenset[str] = frozenset({"rectangular", "generic_prismatic"})


@dataclass(frozen=True)
class PhysicalHypothesis:
    """Declarative physical assumption of the Euler-Bernoulli beam oracle."""

    hypothesis_id: str
    name: str
    statement: str
    mathematical_form: str
    failure_mode: str


PHYSICAL_HYPOTHESES: tuple[PhysicalHypothesis, ...] = (
    PhysicalHypothesis(
        hypothesis_id="EB-H1",
        name="Slender beam kinematics (Euler-Bernoulli)",
        statement=(
            "Cross-sections initially plane and perpendicular to the neutral axis "
            "remain plane and perpendicular after bending; transverse shear "
            "deformation and rotary inertia are neglected."
        ),
        mathematical_form=(
            "L / h >= 10 when section height h is specified (heuristic; "
            "slenderness is UNVERIFIED, not proven, when h is omitted)"
        ),
        failure_mode="Deep/thick beams require Timoshenko beam theory or 2D/3D elasticity.",
    ),
    PhysicalHypothesis(
        hypothesis_id="EB-H2",
        name="Small deflections and small rotations",
        statement=(
            "Transverse deflections and slopes remain small enough that exact "
            "curvature w'' / (1 + (w')^2)^(3/2) is accurately approximated by w''."
        ),
        mathematical_form="max(|w|) / L <= 0.01 and max(|w'|) <= 0.05 rad",
        failure_mode="Large deflections require geometrically nonlinear beam theory.",
    ),
    PhysicalHypothesis(
        hypothesis_id="EB-H3",
        name="Linear elastic, homogeneous, isotropic material",
        statement=(
            "Constitutive response is linear elastic with constant scalar Young's "
            "modulus E > 0, no yielding, no viscoelastic creep, and no anisotropy."
        ),
        mathematical_form="sigma = E * epsilon, E = const > 0",
        failure_mode=(
            "Invalid for MDF, particleboard, wood composites, plastics under creep, "
            "or inelastic regimes."
        ),
    ),
    PhysicalHypothesis(
        hypothesis_id="EB-H4",
        name="Uniform prismatic cross-section",
        statement=(
            "Second moment of area I > 0 is constant along the full span x in [0, L], "
            "with symmetric bending and no torsion or lateral-torsional buckling."
        ),
        mathematical_form="I(x) = I = const > 0, x in [0, L]",
        failure_mode="Tapered, notched, or asymmetric beams violate constant EI.",
    ),
    PhysicalHypothesis(
        hypothesis_id="EB-H5",
        name="Static uniform distributed transverse load",
        statement=(
            "Load intensity q (N/m) is static and spatially uniform over [0, L], "
            "with positive q downward and positive deflection w(x) downward."
        ),
        mathematical_form="E * I * d^4w/dx^4 = q = const on (0, L)",
        failure_mode="Point loads, partial loads, axial forces, or dynamics are excluded.",
    ),
    PhysicalHypothesis(
        hypothesis_id="EB-H6",
        name="Ideal simply supported boundary conditions",
        statement=(
            "Beam is pinned at x = 0 and roller-supported at x = L with zero "
            "transverse displacement and zero bending moment at both ends."
        ),
        mathematical_form="w(0) = w(L) = 0, w''(0) = w''(L) = 0 (M(0) = M(L) = 0)",
        failure_mode=(
            "Clamped ends, overhangs, or semi-rigid furniture fasteners violate BCs."
        ),
    ),
)


@dataclass(frozen=True)
class ValidityViolation:
    """Single domain or physical-hypothesis violation."""

    code: str
    hypothesis_id: str
    message: str


@dataclass(frozen=True)
class ValidityReport:
    """Result of validating a beam specification against physical hypotheses."""

    status: str  # "VALID" or "BLOCKED"
    is_valid: bool
    violations: tuple[ValidityViolation, ...]
    diagnostics: Mapping[str, float | str | None]

    @property
    def hard_violations(self) -> tuple[ValidityViolation, ...]:
        """Violations that can never be relaxed (anything not an explicit regime heuristic)."""
        return tuple(
            v for v in self.violations if v.code not in RELAXABLE_REGIME_VIOLATION_CODES
        )


class DomainValidationError(ValueError):
    """Raised when a beam case or query point lies outside reliable reference scope."""

    def __init__(self, message: str, report: ValidityReport | None = None) -> None:
        super().__init__(message)
        self.report = report


def _tokenize_material_tag(material_tag: str) -> set[str]:
    normalized = material_tag.strip().lower()
    if not normalized:
        return set()
    tokens = {tok for tok in re.split(r"[^a-z0-9]+", normalized) if tok}
    tokens.add(normalized)
    return tokens


def _collapse_alnum(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def find_blocked_material_match(material_tag: str) -> str | None:
    """Return the matched blocked material term if material_tag names a denylisted material.

    Matches whole tokens and also substrings of the alphanumeric-collapsed tag, so
    aliases such as 'MDF18mm' or 'medium density fiberboard' are caught. The denylist
    is defense in depth only: admissibility is decided by ALLOWED_MATERIAL_TAGS.
    """
    if not isinstance(material_tag, str):
        return None
    tokens = _tokenize_material_tag(material_tag)
    matches = set(tokens.intersection(BLOCKED_MATERIAL_TAGS))
    collapsed = _collapse_alnum(material_tag)
    for term in BLOCKED_MATERIAL_TAGS:
        collapsed_term = _collapse_alnum(term)
        if collapsed_term and collapsed_term in collapsed:
            matches.add(term)
    if matches:
        return sorted(matches)[0]
    return None


def is_allowed_material_tag(material_tag: object) -> bool:
    """True only for an exact member of ALLOWED_MATERIAL_TAGS that is not denylisted."""
    return (
        isinstance(material_tag, str)
        and material_tag in ALLOWED_MATERIAL_TAGS
        and find_blocked_material_match(material_tag) is None
    )


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def is_within_numerical_envelope(value: object, *, allow_zero: bool = False) -> bool:
    """True if value is a finite real whose magnitude lies in the numerical envelope.

    allow_zero admits an exact (signed) zero, e.g. for the distributed load q.
    """
    if not _is_finite_number(value):
        return False
    magnitude = abs(float(value))  # type: ignore[arg-type]
    if magnitude == 0.0:
        return allow_zero
    return NUMERICAL_ENVELOPE_MIN <= magnitude <= NUMERICAL_ENVELOPE_MAX


def is_resolvable_query(x_m: float, length_m: float) -> bool:
    """True if x == 0 or x / L >= MIN_INTERIOR_QUERY_XI (no underflow of tiny coordinates).

    Tests x itself for zero: x / L may round to 0.0 although x > 0.
    """
    return x_m == 0.0 or x_m / length_m >= MIN_INTERIOR_QUERY_XI


def _is_numerically_degenerate(value: float, *, load_is_nonzero: bool) -> bool:
    """Non-finite, or zero/subnormal although q != 0 (silent underflow)."""
    if not math.isfinite(value):
        return True
    return load_is_nonzero and abs(value) < sys.float_info.min


def validate_physical_parameters(
    *,
    length_m: float,
    youngs_modulus_pa: float,
    moment_of_inertia_m4: float,
    distributed_load_n_per_m: float,
    width_m: float | None = None,
    height_m: float | None = None,
    material_tag: str = "isotropic_linear_elastic_reference",
    section_type: str | None = None,
    min_slenderness_ratio: float = DEFAULT_MIN_SLENDERNESS_RATIO,
    max_deflection_to_span_ratio: float = DEFAULT_MAX_DEFLECTION_TO_SPAN_RATIO,
    max_slope_rad: float = DEFAULT_MAX_SLOPE_RAD,
) -> ValidityReport:
    """Check mathematical well-posedness and Euler-Bernoulli physical hypotheses.

    Fail-closed policy: the material must be an exact member of ALLOWED_MATERIAL_TAGS,
    validation thresholds must be finite and > 0, every input magnitude and EI must lie
    in the explicit numerical envelope [NUMERICAL_ENVELOPE_MIN, NUMERICAL_ENVELOPE_MAX]
    (q may be exactly zero), and every characteristic scale must be finite and (for
    q != 0) non-underflowing. A VALID status only means
    the idealized model is internally consistent and inside its heuristic regime; it
    is not a stress, stability, strength, or certification check.
    """
    violations: list[ValidityViolation] = []

    thresholds_ok: dict[str, bool] = {}
    for name, value, hyp_id in (
        ("min_slenderness_ratio", min_slenderness_ratio, "EB-H1"),
        ("max_deflection_to_span_ratio", max_deflection_to_span_ratio, "EB-H2"),
        ("max_slope_rad", max_slope_rad, "EB-H2"),
    ):
        thresholds_ok[name] = _is_finite_number(value) and value > 0.0
        if not thresholds_ok[name]:
            violations.append(
                ValidityViolation(
                    code="INVALID_VALIDATION_THRESHOLD",
                    hypothesis_id=hyp_id,
                    message=f"{name} must be a finite number > 0 (got {value!r}).",
                )
            )

    if not _is_finite_number(length_m) or length_m <= 0.0:
        violations.append(
            ValidityViolation(
                code="INVALID_PHYSICAL_PARAMETER",
                hypothesis_id="EB-H4",
                message=f"length_m must be finite and > 0 (got {length_m!r}).",
            )
        )
    if not _is_finite_number(youngs_modulus_pa) or youngs_modulus_pa <= 0.0:
        violations.append(
            ValidityViolation(
                code="INVALID_PHYSICAL_PARAMETER",
                hypothesis_id="EB-H3",
                message=f"youngs_modulus_pa must be finite and > 0 (got {youngs_modulus_pa!r}).",
            )
        )
    if not _is_finite_number(moment_of_inertia_m4) or moment_of_inertia_m4 <= 0.0:
        violations.append(
            ValidityViolation(
                code="INVALID_PHYSICAL_PARAMETER",
                hypothesis_id="EB-H4",
                message=f"moment_of_inertia_m4 must be finite and > 0 (got {moment_of_inertia_m4!r}).",
            )
        )
    if not _is_finite_number(distributed_load_n_per_m):
        violations.append(
            ValidityViolation(
                code="INVALID_PHYSICAL_PARAMETER",
                hypothesis_id="EB-H5",
                message=f"distributed_load_n_per_m must be finite (got {distributed_load_n_per_m!r}).",
            )
        )
    if width_m is not None and (not _is_finite_number(width_m) or width_m <= 0.0):
        violations.append(
            ValidityViolation(
                code="INVALID_PHYSICAL_PARAMETER",
                hypothesis_id="EB-H4",
                message=f"width_m must be finite and > 0 when provided (got {width_m!r}).",
            )
        )
    if height_m is not None and (not _is_finite_number(height_m) or height_m <= 0.0):
        violations.append(
            ValidityViolation(
                code="INVALID_PHYSICAL_PARAMETER",
                hypothesis_id="EB-H1",
                message=f"height_m must be finite and > 0 when provided (got {height_m!r}).",
            )
        )

    blocked_match = find_blocked_material_match(material_tag)
    if blocked_match is not None:
        violations.append(
            ValidityViolation(
                code="UNSUPPORTED_MATERIAL_NON_ISOTROPIC_CREEP",
                hypothesis_id="EB-H3",
                message=(
                    f"Material tag {material_tag!r} matched blocked material "
                    f"{blocked_match!r}. Euler-Bernoulli reference must NOT be "
                    "applied to MDF, particleboard, or wood/anisotropic materials."
                ),
            )
        )
    elif not is_allowed_material_tag(material_tag):
        violations.append(
            ValidityViolation(
                code="UNSUPPORTED_MATERIAL_NOT_ALLOWLISTED",
                hypothesis_id="EB-H3",
                message=(
                    f"Material tag {material_tag!r} is not an exact member of the "
                    f"allowlist {sorted(ALLOWED_MATERIAL_TAGS)}; unknown, empty, "
                    "composite, or nonlinear materials are blocked (fail closed)."
                ),
            )
        )

    # --- Cross-section declaration and geometric consistency (EB-H4) ---
    width_ok = width_m is not None and _is_finite_number(width_m) and width_m > 0.0
    height_ok = height_m is not None and _is_finite_number(height_m) and height_m > 0.0
    inertia_ok = _is_finite_number(moment_of_inertia_m4) and moment_of_inertia_m4 > 0.0
    effective_section: str | None = section_type
    rectangular_inertia: float | None = None
    if section_type is not None and section_type not in SECTION_TYPES:
        violations.append(
            ValidityViolation(
                code="SECTION_GEOMETRY_INCONSISTENT",
                hypothesis_id="EB-H4",
                message=(
                    f"section_type {section_type!r} is unknown; expected one of "
                    f"{sorted(SECTION_TYPES)} or None."
                ),
            )
        )
        effective_section = None
    elif section_type is None and width_m is not None and height_m is not None:
        # b and h together imply a rectangular section unless another type is declared.
        effective_section = "rectangular"

    if effective_section == "rectangular":
        if width_m is None or height_m is None:
            violations.append(
                ValidityViolation(
                    code="SECTION_GEOMETRY_INCONSISTENT",
                    hypothesis_id="EB-H4",
                    message="Rectangular section requires both width_m and height_m.",
                )
            )
        elif width_ok and height_ok and inertia_ok:
            try:
                rectangular_inertia = (width_m * (height_m**3)) / 12.0
            except OverflowError:
                rectangular_inertia = math.inf
            if not math.isfinite(rectangular_inertia) or not math.isclose(
                moment_of_inertia_m4,
                rectangular_inertia,
                rel_tol=RECTANGULAR_INERTIA_REL_TOL,
                abs_tol=0.0,
            ):
                violations.append(
                    ValidityViolation(
                        code="SECTION_GEOMETRY_INCONSISTENT",
                        hypothesis_id="EB-H4",
                        message=(
                            f"moment_of_inertia_m4={moment_of_inertia_m4!r} does not match "
                            f"rectangular b*h^3/12={rectangular_inertia!r}; declare "
                            "section_type='generic_prismatic' if b/h are not a solid rectangle."
                        ),
                    )
                )

    slenderness: float | None = None
    slenderness_status = "UNVERIFIED_HEIGHT_NOT_PROVIDED"
    max_deflection_over_span: float | None = None
    max_slope_abs_rad: float | None = None

    has_positive_core = (
        _is_finite_number(length_m)
        and length_m > 0.0
        and _is_finite_number(youngs_modulus_pa)
        and youngs_modulus_pa > 0.0
        and inertia_ok
        and _is_finite_number(distributed_load_n_per_m)
    )

    if has_positive_core and height_ok:
        slenderness = length_m / height_m
        if not math.isfinite(slenderness):
            slenderness_status = "NUMERICAL_DOMAIN_VIOLATION"
            violations.append(
                ValidityViolation(
                    code="NUMERICAL_DOMAIN_VIOLATION",
                    hypothesis_id="EB-H1",
                    message=f"Slenderness L/h overflows (L={length_m!r}, h={height_m!r}).",
                )
            )
        elif thresholds_ok["min_slenderness_ratio"]:
            slenderness_status = "HEURISTIC_CHECKED"
            if slenderness < min_slenderness_ratio:
                violations.append(
                    ValidityViolation(
                        code="SLENDERNESS_VIOLATION_TIMOSHENKO_REGIME",
                        hypothesis_id="EB-H1",
                        message=(
                            f"Slenderness ratio L/h = {slenderness:.3f} is below minimum "
                            f"{min_slenderness_ratio:.1f}; shear deformation cannot be neglected."
                        ),
                    )
                )

    scales_ok = False
    if has_positive_core:
        abs_q = abs(distributed_load_n_per_m)
        load_is_nonzero = abs_q > 0.0
        ei = youngs_modulus_pa * moment_of_inertia_m4
        degenerate: list[str] = []
        # Primary guarantee: explicit envelope on every input magnitude and on EI.
        envelope_inputs: list[tuple[str, object, bool]] = [
            ("length_m", length_m, False),
            ("youngs_modulus_pa", youngs_modulus_pa, False),
            ("moment_of_inertia_m4", moment_of_inertia_m4, False),
            ("EI", ei, False),
            ("distributed_load_n_per_m", distributed_load_n_per_m, True),
        ]
        if width_ok:
            envelope_inputs.append(("width_m", width_m, False))
        if height_ok:
            envelope_inputs.append(("height_m", height_m, False))
        degenerate.extend(
            f"{name}={value!r} outside envelope "
            f"[{NUMERICAL_ENVELOPE_MIN:g}, {NUMERICAL_ENVELOPE_MAX:g}]"
            for name, value, allow_zero in envelope_inputs
            if not is_within_numerical_envelope(value, allow_zero=allow_zero)
        )
        if not degenerate:
            # Defense in depth: the exact expressions used by EulerBernoulliOracle and the
            # Navier solvers (same operation order), checked for overflow/underflow.
            try:
                candidates = {
                    "deflection_scale": (abs_q * (length_m**4)) / ei,
                    "slope_scale": (abs_q * (length_m**3)) / ei,
                    "curvature_scale": (abs_q * (length_m**2)) / ei,
                    "third_derivative_scale": (abs_q * length_m) / ei,
                    "fourth_derivative_scale": abs_q / ei,
                    "moment_scale": abs_q * (length_m**2),
                    "shear_scale": abs_q * length_m,
                    "max_deflection": (5.0 * abs_q * (length_m**4)) / (384.0 * ei),
                    "end_slope": (abs_q * (length_m**3)) / (24.0 * ei),
                    "strain_energy": (abs_q * abs_q * (length_m**5)) / (240.0 * ei),
                    "navier_deflection_prefactor": (
                        (4.0 * abs_q * (length_m**4)) / ((math.pi**5) * ei)
                    ),
                    "navier_curvature_prefactor": (
                        (4.0 * abs_q * (length_m**2)) / ((math.pi**3) * ei)
                    ),
                }
            except (OverflowError, ZeroDivisionError) as exc:
                degenerate.append(f"{type(exc).__name__}: {exc}")
            else:
                degenerate.extend(
                    f"{name}={value!r}"
                    for name, value in candidates.items()
                    if _is_numerically_degenerate(value, load_is_nonzero=load_is_nonzero)
                )
        if degenerate:
            violations.append(
                ValidityViolation(
                    code="NUMERICAL_DOMAIN_VIOLATION",
                    hypothesis_id="EB-H4",
                    message=(
                        "Inputs are outside the float64 numerical envelope or EI/derived "
                        f"scales overflow/underflow: {', '.join(degenerate)}."
                    ),
                )
            )
        else:
            scales_ok = True

    if scales_ok:
        max_w = candidates["max_deflection"]
        max_deflection_over_span = max_w / length_m
        max_slope_abs_rad = candidates["end_slope"]

        if (
            thresholds_ok["max_deflection_to_span_ratio"]
            and max_deflection_over_span > max_deflection_to_span_ratio
        ):
            violations.append(
                ValidityViolation(
                    code="SMALL_DEFLECTION_HYPOTHESIS_VIOLATED",
                    hypothesis_id="EB-H2",
                    message=(
                        f"max(|w|)/L = {max_deflection_over_span:.6g} exceeds small-deflection "
                        f"limit {max_deflection_to_span_ratio:.6g}."
                    ),
                )
            )
        if thresholds_ok["max_slope_rad"] and max_slope_abs_rad > max_slope_rad:
            violations.append(
                ValidityViolation(
                    code="SMALL_SLOPE_HYPOTHESIS_VIOLATED",
                    hypothesis_id="EB-H2",
                    message=(
                        f"max(|w'|) = {max_slope_abs_rad:.6g} rad exceeds small-slope "
                        f"limit {max_slope_rad:.6g} rad."
                    ),
                )
            )

    is_valid = len(violations) == 0
    return ValidityReport(
        status="VALID" if is_valid else "BLOCKED",
        is_valid=is_valid,
        violations=tuple(violations),
        diagnostics={
            "material_tag": material_tag,
            "section_type": effective_section or "unspecified",
            "rectangular_inertia_m4": rectangular_inertia,
            "slenderness_ratio": slenderness,
            "slenderness_status": slenderness_status,
            "max_deflection_to_span_ratio": max_deflection_over_span,
            "max_slope_abs_rad": max_slope_abs_rad,
            "regime_scope": (
                "HEURISTIC_ONLY: no stress, yield, buckling, strength, connection, "
                "or certification checks"
            ),
        },
    )
