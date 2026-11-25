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
from typing import Mapping


PROVISIONAL_FORMAT_VERSION = "0.1.0-provisional-issue-13"

DEFAULT_MIN_SLENDERNESS_RATIO = 10.0
DEFAULT_MAX_DEFLECTION_TO_SPAN_RATIO = 0.01
DEFAULT_MAX_SLOPE_RAD = 0.05

SCOPE_DISCLAIMERS: Mapping[str, object] = {
    "schema_status": "PROVISIONAL_LOCAL_ONLY",
    "format_version": PROVISIONAL_FORMAT_VERSION,
    "interoperable_manifest": False,
    "structural_certification": False,
    "fabrication_authorized": False,
    "mdf_applicable": False,
    "summary": (
        "Research-only analytical reference for an idealized simply supported "
        "Euler-Bernoulli beam in SI units. NOT applicable to MDF, particleboard, "
        "or wood composites (anisotropy, creep, moisture sensitivity, and "
        "non-ideal joints require empirical testing and licensed engineering "
        "review). NOT structural certification and NOT fabrication authorization."
    ),
}

BLOCKED_MATERIAL_TAGS: frozenset[str] = frozenset(
    {
        "mdf",
        "hdf",
        "mdp",
        "aglomerado",
        "particleboard",
        "chipboard",
        "plywood",
        "compensado",
        "osb",
        "wood",
        "timber",
        "madeira",
        "wood_composite",
        "orthotropic",
        "anisotropic",
        "viscoelastic",
    }
)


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
        mathematical_form="L / h >= 10 when section height h is specified",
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


def find_blocked_material_match(material_tag: str) -> str | None:
    """Return the matched blocked material token if material_tag is disallowed."""
    tokens = _tokenize_material_tag(material_tag)
    matches = sorted(tokens.intersection(BLOCKED_MATERIAL_TAGS))
    if matches:
        return matches[0]
    return None


def validate_physical_parameters(
    *,
    length_m: float,
    youngs_modulus_pa: float,
    moment_of_inertia_m4: float,
    distributed_load_n_per_m: float,
    width_m: float | None = None,
    height_m: float | None = None,
    material_tag: str = "isotropic_linear_elastic_reference",
    min_slenderness_ratio: float = DEFAULT_MIN_SLENDERNESS_RATIO,
    max_deflection_to_span_ratio: float = DEFAULT_MAX_DEFLECTION_TO_SPAN_RATIO,
    max_slope_rad: float = DEFAULT_MAX_SLOPE_RAD,
) -> ValidityReport:
    """Check mathematical well-posedness and Euler-Bernoulli physical hypotheses."""
    violations: list[ValidityViolation] = []

    def _is_finite_number(value: object) -> bool:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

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

    slenderness: float | None = None
    max_deflection_over_span: float | None = None
    max_slope_abs_rad: float | None = None

    has_positive_core = (
        _is_finite_number(length_m)
        and length_m > 0.0
        and _is_finite_number(youngs_modulus_pa)
        and youngs_modulus_pa > 0.0
        and _is_finite_number(moment_of_inertia_m4)
        and moment_of_inertia_m4 > 0.0
        and _is_finite_number(distributed_load_n_per_m)
    )

    if has_positive_core and height_m is not None and _is_finite_number(height_m) and height_m > 0.0:
        slenderness = length_m / height_m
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

    if has_positive_core:
        ei = youngs_modulus_pa * moment_of_inertia_m4
        abs_q = abs(distributed_load_n_per_m)
        max_w = (5.0 * abs_q * (length_m**4)) / (384.0 * ei)
        max_deflection_over_span = max_w / length_m
        max_slope_abs_rad = (abs_q * (length_m**3)) / (24.0 * ei)

        if max_deflection_over_span > max_deflection_to_span_ratio:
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
        if max_slope_abs_rad > max_slope_rad:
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
            "slenderness_ratio": slenderness,
            "max_deflection_to_span_ratio": max_deflection_over_span,
            "max_slope_abs_rad": max_slope_abs_rad,
        },
    )
