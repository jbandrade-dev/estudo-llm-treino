"""Analytical Euler-Bernoulli simply supported beam oracle in SI units.

Governing ODE (uniform section, constant distributed load q):
    E * I * d^4w/dx^4 = q,   x in (0, L)

Boundary conditions (simply supported):
    w(0) = w(L) = 0
    w''(0) = w''(L) = 0   (equivalently M(0) = M(L) = 0)

Sign convention (matching docs/ENGMATH_RESEARCH_ROADMAP.md, section 03):
    - Positive distributed load q > 0 acts downward (N/m).
    - Positive deflection w(x) > 0 is downward (m).
    - Bending moment M(x) = -E * I * w''(x) (N*m), positive sagging.
    - Shear force V(x) = dM/dx = -E * I * w'''(x) (N).

Analytical closed-form solution:
    w(x) = q * x * (L^3 - 2*L*x^2 + x^3) / (24 * E * I)
         = q * x * (L - x) * (L^2 + x * (L - x)) / (24 * E * I)
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
import sys
from typing import Iterable

from .hypotheses import (
    DEFAULT_MAX_DEFLECTION_TO_SPAN_RATIO,
    DEFAULT_MAX_SLOPE_RAD,
    DEFAULT_MIN_SLENDERNESS_RATIO,
    MIN_INTERIOR_QUERY_XI,
    DomainValidationError,
    ValidityReport,
    is_resolvable_query,
    validate_physical_parameters,
)


def _require_finite_result(value: float, name: str, *, nonzero: bool = False) -> float:
    """Reject non-finite results and, when the exact value is nonzero, false zeros.

    nonzero=True means every exact factor is nonzero, so a result below the smallest
    normal float64 can only come from underflow (backstop for the numerical envelope).
    """
    if not math.isfinite(value):
        raise DomainValidationError(
            f"{name} evaluated to non-finite {value!r}; outside the float64 reference envelope."
        )
    if nonzero and abs(value) < sys.float_info.min:
        raise DomainValidationError(
            f"{name} evaluated to {value!r} although its exact value is nonzero "
            "(float64 underflow); outside the numerical reference envelope."
        )
    return value


def _require_finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real number (got {value!r}).")
    return float(value)


def _require_positive(value: float, name: str) -> float:
    val = _require_finite(value, name)
    if val <= 0.0:
        raise ValueError(f"{name} must be strictly positive (got {value!r}).")
    return val


def mm_to_m(value_mm: float) -> float:
    """Convert millimeters to meters (SI)."""
    return _require_finite(value_mm, "value_mm") * 1e-3


def m_to_mm(value_m: float) -> float:
    """Convert meters (SI) to millimeters."""
    return _require_finite(value_m, "value_m") * 1e3


def gpa_to_pa(value_gpa: float) -> float:
    """Convert gigapascals (GPa) to pascals (Pa, SI)."""
    return _require_finite(value_gpa, "value_gpa") * 1e9


def mpa_to_pa(value_mpa: float) -> float:
    """Convert megapascals (MPa) to pascals (Pa, SI)."""
    return _require_finite(value_mpa, "value_mpa") * 1e6


def kn_per_m_to_n_per_m(value_kn_per_m: float) -> float:
    """Convert kN/m to N/m (SI)."""
    return _require_finite(value_kn_per_m, "value_kn_per_m") * 1e3


def rectangular_inertia_m4(width_m: float, height_m: float) -> float:
    """Second moment of area I = b * h^3 / 12 (m^4) for a rectangular section."""
    b = _require_positive(width_m, "width_m")
    h = _require_positive(height_m, "height_m")
    return (b * (h**3)) / 12.0


def _validate_xi(xi: float) -> float:
    val = _require_finite(xi, "xi")
    if val < 0.0 or val > 1.0:
        raise DomainValidationError(
            f"Dimensionless coordinate xi={val!r} lies outside [0, 1]."
        )
    return val


def dimensionless_deflection(xi: float) -> float:
    """Canonical dimensionless deflection w_hat(xi) solving w_hat''''(xi) = 1.

    w_hat(xi) = xi * (1 - 2*xi^2 + xi^3) / 24
              = xi * (1 - xi) * (1 + xi * (1 - xi)) / 24
    """
    val = _validate_xi(xi)
    u = 1.0 - val
    return (val * u * (1.0 + val * u)) / 24.0


def dimensionless_slope(xi: float) -> float:
    """First derivative dw_hat/dxi = (1 - 6*xi^2 + 4*xi^3) / 24."""
    val = _validate_xi(xi)
    s = val - 0.5
    return (s * (4.0 * s * s - 3.0)) / 24.0


def dimensionless_curvature(xi: float) -> float:
    """Second derivative d^2w_hat/dxi^2 = -0.5 * xi * (1 - xi)."""
    val = _validate_xi(xi)
    return -0.5 * val * (1.0 - val)


def dimensionless_third_derivative(xi: float) -> float:
    """Third derivative d^3w_hat/dxi^3 = xi - 0.5."""
    val = _validate_xi(xi)
    return val - 0.5


def dimensionless_fourth_derivative(xi: float) -> float:
    """Fourth derivative d^4w_hat/dxi^4 = 1.0."""
    _validate_xi(xi)
    return 1.0


def dimensionless_ode_residual(xi: float) -> float:
    """Dimensionless PDE residual w_hat''''(xi) - 1 = 0."""
    return dimensionless_fourth_derivative(xi) - 1.0


@dataclass(frozen=True)
class BeamSpec:
    """Physical specification of a simply supported uniform beam in SI units."""

    length_m: float
    youngs_modulus_pa: float
    moment_of_inertia_m4: float
    distributed_load_n_per_m: float
    width_m: float | None = None
    height_m: float | None = None
    material_tag: str = "isotropic_linear_elastic_reference"
    case_id: str = "unnamed_beam"
    notes: str = ""
    # None: rectangular is implied when both width_m and height_m are given.
    # "generic_prismatic": b/h are envelope dimensions; I is not derived from them.
    section_type: str | None = None

    @property
    def flexural_rigidity_nm2(self) -> float:
        """Flexural rigidity EI in N*m^2."""
        return self.youngs_modulus_pa * self.moment_of_inertia_m4

    @property
    def slenderness_ratio(self) -> float | None:
        """Span-to-depth ratio L/h when height_m is specified."""
        if self.height_m is None or self.height_m == 0.0:
            return None
        return self.length_m / self.height_m

    @classmethod
    def from_rectangular_section(
        cls,
        *,
        length_m: float,
        width_m: float,
        height_m: float,
        youngs_modulus_pa: float,
        distributed_load_n_per_m: float,
        material_tag: str = "isotropic_linear_elastic_reference",
        case_id: str = "unnamed_rectangular_beam",
        notes: str = "",
    ) -> "BeamSpec":
        """Construct a BeamSpec from SI rectangular cross-section dimensions."""
        inertia = rectangular_inertia_m4(width_m, height_m)
        return cls(
            length_m=length_m,
            youngs_modulus_pa=youngs_modulus_pa,
            moment_of_inertia_m4=inertia,
            distributed_load_n_per_m=distributed_load_n_per_m,
            width_m=width_m,
            height_m=height_m,
            material_tag=material_tag,
            case_id=case_id,
            notes=notes,
            section_type="rectangular",
        )


@dataclass(frozen=True)
class BeamScales:
    """Characteristic SI scales for nondimensionalizing the beam problem."""

    length_scale_m: float
    deflection_scale_m: float
    signed_deflection_scale_m: float
    slope_scale_rad: float
    curvature_scale_inv_m: float
    third_derivative_scale_inv_m2: float
    fourth_derivative_scale_inv_m3: float
    moment_scale_nm: float
    shear_scale_n: float
    load_scale_n_per_m: float


@dataclass(frozen=True)
class BeamEvaluation:
    """Complete analytical evaluation at a single longitudinal position x."""

    x_m: float
    xi: float
    deflection_m: float
    slope_rad: float
    curvature_inv_m: float
    third_derivative_inv_m2: float
    fourth_derivative_inv_m3: float
    bending_moment_nm: float
    shear_force_n: float
    ode_residual_n_per_m: float


def validate_beam_spec(
    spec: BeamSpec,
    *,
    min_slenderness_ratio: float = DEFAULT_MIN_SLENDERNESS_RATIO,
    max_deflection_to_span_ratio: float = DEFAULT_MAX_DEFLECTION_TO_SPAN_RATIO,
    max_slope_rad: float = DEFAULT_MAX_SLOPE_RAD,
) -> ValidityReport:
    """Validate a BeamSpec against Euler-Bernoulli physical hypotheses."""
    return validate_physical_parameters(
        length_m=spec.length_m,
        youngs_modulus_pa=spec.youngs_modulus_pa,
        moment_of_inertia_m4=spec.moment_of_inertia_m4,
        distributed_load_n_per_m=spec.distributed_load_n_per_m,
        width_m=spec.width_m,
        height_m=spec.height_m,
        material_tag=spec.material_tag,
        section_type=spec.section_type,
        min_slenderness_ratio=min_slenderness_ratio,
        max_deflection_to_span_ratio=max_deflection_to_span_ratio,
        max_slope_rad=max_slope_rad,
    )


def require_admissible_spec(
    spec: BeamSpec,
    *,
    enforce_physical_regime: bool = True,
    min_slenderness_ratio: float = DEFAULT_MIN_SLENDERNESS_RATIO,
    max_deflection_to_span_ratio: float = DEFAULT_MAX_DEFLECTION_TO_SPAN_RATIO,
    max_slope_rad: float = DEFAULT_MAX_SLOPE_RAD,
) -> ValidityReport:
    """Fail-closed gate shared by the oracle and the independent solvers.

    Hard violations (invalid parameters, non-allowlisted or blocked materials,
    numerical overflow/underflow, inconsistent sections, invalid thresholds) always
    raise. enforce_physical_regime=False relaxes only the heuristic regime checks
    (L/h, small deflection, small slope) for mathematical studies; the returned
    report still says BLOCKED in that case.
    """
    if not isinstance(spec, BeamSpec):
        raise TypeError(f"spec must be a BeamSpec (got {type(spec).__name__}).")
    report = validate_beam_spec(
        spec,
        min_slenderness_ratio=min_slenderness_ratio,
        max_deflection_to_span_ratio=max_deflection_to_span_ratio,
        max_slope_rad=max_slope_rad,
    )
    blocking = report.violations if enforce_physical_regime else report.hard_violations
    if blocking:
        reasons = "; ".join(f"[{v.code}] {v.message}" for v in blocking)
        raise DomainValidationError(
            f"Beam case {spec.case_id!r} is BLOCKED: {reasons}",
            report=report,
        )
    return report


class EulerBernoulliOracle:
    """Closed-form analytical oracle for a simply supported uniform beam."""

    def __init__(
        self,
        spec: BeamSpec,
        *,
        enforce_physical_regime: bool = True,
        min_slenderness_ratio: float = DEFAULT_MIN_SLENDERNESS_RATIO,
        max_deflection_to_span_ratio: float = DEFAULT_MAX_DEFLECTION_TO_SPAN_RATIO,
        max_slope_rad: float = DEFAULT_MAX_SLOPE_RAD,
    ) -> None:
        # Material exclusion and numerical well-posedness are never bypassable.
        self._report = require_admissible_spec(
            spec,
            enforce_physical_regime=enforce_physical_regime,
            min_slenderness_ratio=min_slenderness_ratio,
            max_deflection_to_span_ratio=max_deflection_to_span_ratio,
            max_slope_rad=max_slope_rad,
        )
        self._spec = spec
        self._regime_enforced = enforce_physical_regime
        self._loaded = spec.distributed_load_n_per_m != 0.0
        self._scales = self._compute_scales(spec)

    @staticmethod
    def _compute_scales(spec: BeamSpec) -> BeamScales:
        span = spec.length_m
        ei = spec.flexural_rigidity_nm2
        q = spec.distributed_load_n_per_m
        abs_q = abs(q)
        loaded = abs_q > 0.0
        signed_w = (q * (span**4)) / ei
        abs_w = (abs_q * (span**4)) / ei
        scales = BeamScales(
            length_scale_m=span,
            deflection_scale_m=abs_w,
            signed_deflection_scale_m=signed_w,
            slope_scale_rad=(abs_q * (span**3)) / ei,
            curvature_scale_inv_m=(abs_q * (span**2)) / ei,
            third_derivative_scale_inv_m2=(abs_q * span) / ei,
            fourth_derivative_scale_inv_m3=abs_q / ei,
            moment_scale_nm=abs_q * (span**2),
            shear_scale_n=abs_q * span,
            load_scale_n_per_m=abs_q,
        )
        for name, value in vars(scales).items():
            _require_finite_result(value, name, nonzero=loaded or name == "length_scale_m")
        return scales

    @property
    def spec(self) -> BeamSpec:
        return self._spec

    @property
    def validity_report(self) -> ValidityReport:
        return self._report

    @property
    def regime_enforced(self) -> bool:
        """False when heuristic regime checks were relaxed (mathematical study only)."""
        return self._regime_enforced

    @property
    def scales(self) -> BeamScales:
        return self._scales

    def _validate_x(self, x_m: float) -> float:
        val = _require_finite(x_m, "x_m")
        if val < 0.0 or val > self._spec.length_m:
            raise DomainValidationError(
                f"Coordinate x_m={val!r} lies outside beam domain [0, {self._spec.length_m}]."
            )
        if not is_resolvable_query(val, self._spec.length_m):
            raise DomainValidationError(
                f"Coordinate x_m={val!r} has x/L below {MIN_INTERIOR_QUERY_XI:g}; outside the "
                "numerical reference envelope (would underflow)."
            )
        return val

    def _interior(self, x: float) -> bool:
        """True when q != 0 and 0 < x < L, i.e. w, w'' and M are exactly nonzero."""
        return self._loaded and 0.0 < x < self._spec.length_m

    def to_dimensionless_x(self, x_m: float) -> float:
        """Map physical coordinate x in [0, L] to xi = x / L in [0, 1]."""
        val = self._validate_x(x_m)
        return val / self._spec.length_m

    def from_dimensionless_x(self, xi: float) -> float:
        """Map dimensionless coordinate xi in [0, 1] to physical x = xi * L.

        The result is checked with the same query contract as deflection() and friends
        (x == 0 or x / L >= MIN_INTERIOR_QUERY_XI), so every returned coordinate can be
        evaluated; e.g. xi = 1e-101 raises DomainValidationError.
        """
        val = _validate_xi(xi)
        return self._validate_x(val * self._spec.length_m)

    def to_dimensionless_deflection(self, w_m: float) -> float:
        """Normalize physical deflection w(x) by signed characteristic scale q*L^4/(EI)."""
        val = _require_finite(w_m, "w_m")
        if self._scales.signed_deflection_scale_m == 0.0:
            raise ValueError(
                "Characteristic deflection scale is zero (q = 0); dimensionless deflection is undefined."
            )
        return val / self._scales.signed_deflection_scale_m

    def deflection(self, x_m: float) -> float:
        """Exact analytical deflection w(x) in meters (boundary-exact factored form)."""
        x = self._validate_x(x_m)
        span = self._spec.length_m
        u = span - x
        ei = self._spec.flexural_rigidity_nm2
        return _require_finite_result(
            (self._spec.distributed_load_n_per_m * x * u * (span * span + x * u)) / (24.0 * ei),
            "deflection",
            nonzero=self._interior(x),
        )

    def deflection_expanded_form(self, x_m: float) -> float:
        """Roadmap expanded polynomial form q*x*(L^3 - 2*L*x^2 + x^3)/(24*E*I).

        Evaluated in exact rational arithmetic on the binary float64 inputs (L, E, I, q, x)
        and rounded once (REV13-R3-1): in float64 the expanded bracket cancels
        catastrophically near x = L (condition number ~ 4L/(L - x)), giving false zeros
        and wrong signs. The result is therefore exactly 0.0 at both supports and the
        correctly rounded expanded polynomial elsewhere.
        """
        x = self._validate_x(x_m)
        span = Fraction(self._spec.length_m)
        fx = Fraction(x)
        ei = Fraction(self._spec.youngs_modulus_pa) * Fraction(self._spec.moment_of_inertia_m4)
        exact = (
            Fraction(self._spec.distributed_load_n_per_m)
            * fx
            * (span**3 - 2 * span * fx**2 + fx**3)
            / (24 * ei)
        )
        return _require_finite_result(
            float(exact),
            "deflection_expanded_form",
            nonzero=self._interior(x),
        )

    def slope(self, x_m: float) -> float:
        """Exact first derivative w'(x) in radians (antisymmetric centered form)."""
        x = self._validate_x(x_m)
        span = self._spec.length_m
        s = x - 0.5 * span
        ei = self._spec.flexural_rigidity_nm2
        return _require_finite_result(
            (self._spec.distributed_load_n_per_m * s * (4.0 * s * s - 3.0 * span * span))
            / (24.0 * ei),
            "slope",
            nonzero=self._loaded and s != 0.0,
        )

    def curvature(self, x_m: float) -> float:
        """Exact second derivative w''(x) in m^-1."""
        x = self._validate_x(x_m)
        span = self._spec.length_m
        ei = self._spec.flexural_rigidity_nm2
        return _require_finite_result(
            -(self._spec.distributed_load_n_per_m * x * (span - x)) / (2.0 * ei),
            "curvature",
            nonzero=self._interior(x),
        )

    def third_derivative(self, x_m: float) -> float:
        """Exact third derivative w'''(x) in m^-2."""
        x = self._validate_x(x_m)
        span = self._spec.length_m
        ei = self._spec.flexural_rigidity_nm2
        s = x - 0.5 * span
        return _require_finite_result(
            (self._spec.distributed_load_n_per_m * s) / ei,
            "third_derivative",
            nonzero=self._loaded and s != 0.0,
        )

    def fourth_derivative(self, x_m: float) -> float:
        """Exact fourth derivative w''''(x) = q / (E*I) in m^-3."""
        self._validate_x(x_m)
        return _require_finite_result(
            self._spec.distributed_load_n_per_m / self._spec.flexural_rigidity_nm2,
            "fourth_derivative",
            nonzero=self._loaded,
        )

    def bending_moment(self, x_m: float) -> float:
        """Bending moment M(x) = -E*I*w''(x) = (q/2)*x*(L - x) in N*m."""
        x = self._validate_x(x_m)
        return _require_finite_result(
            0.5 * self._spec.distributed_load_n_per_m * x * (self._spec.length_m - x),
            "bending_moment",
            nonzero=self._interior(x),
        )

    def shear_force(self, x_m: float) -> float:
        """Shear force V(x) = -E*I*w'''(x) = q*(L/2 - x) in N."""
        x = self._validate_x(x_m)
        arm = 0.5 * self._spec.length_m - x
        return _require_finite_result(
            self._spec.distributed_load_n_per_m * arm,
            "shear_force",
            nonzero=self._loaded and arm != 0.0,
        )

    def ode_residual(self, x_m: float) -> float:
        """PDE residual E*I*w''''(x) - q in N/m (identically 0 for exact solution)."""
        ei = self._spec.flexural_rigidity_nm2
        return _require_finite_result(
            ei * self.fourth_derivative(x_m) - self._spec.distributed_load_n_per_m,
            "ode_residual",
        )

    def max_deflection_m(self) -> float:
        """Signed midspan deflection w(L/2) = 5*q*L^4 / (384*E*I) in meters."""
        return _require_finite_result(
            (5.0 * self._spec.distributed_load_n_per_m * (self._spec.length_m**4))
            / (384.0 * self._spec.flexural_rigidity_nm2),
            "max_deflection_m",
            nonzero=self._loaded,
        )

    def max_bending_moment_nm(self) -> float:
        """Signed midspan bending moment M(L/2) = q*L^2 / 8 in N*m."""
        return _require_finite_result(
            (self._spec.distributed_load_n_per_m * (self._spec.length_m**2)) / 8.0,
            "max_bending_moment_nm",
            nonzero=self._loaded,
        )

    def end_slope_rad(self) -> float:
        """Signed slope at left support w'(0) = q*L^3 / (24*E*I) in rad."""
        return _require_finite_result(
            (self._spec.distributed_load_n_per_m * (self._spec.length_m**3))
            / (24.0 * self._spec.flexural_rigidity_nm2),
            "end_slope_rad",
            nonzero=self._loaded,
        )

    def support_reactions_n(self) -> tuple[float, float]:
        """Upward vertical reaction forces (R_left, R_right) in N.

        Negative values (q < 0) require idealized bilateral supports that can pull
        the beam down; a unilateral roller without anchorage would lift off.
        """
        reaction = _require_finite_result(
            0.5 * self._spec.distributed_load_n_per_m * self._spec.length_m,
            "support_reaction",
            nonzero=self._loaded,
        )
        return (reaction, reaction)

    def strain_energy_j(self) -> float:
        """Elastic bending strain energy U = q^2 * L^5 / (240 * E * I) in Joules."""
        q = self._spec.distributed_load_n_per_m
        span = self._spec.length_m
        return _require_finite_result(
            (q * q * (span**5)) / (240.0 * self._spec.flexural_rigidity_nm2),
            "strain_energy_j",
            nonzero=self._loaded,
        )

    def evaluate_at(self, x_m: float) -> BeamEvaluation:
        """Evaluate deflection, all derivatives up to 4th order, M, V, and residual."""
        x = self._validate_x(x_m)
        xi = x / self._spec.length_m
        w = self.deflection(x)
        w1 = self.slope(x)
        w2 = self.curvature(x)
        w3 = self.third_derivative(x)
        w4 = self.fourth_derivative(x)
        moment = self.bending_moment(x)
        shear = self.shear_force(x)
        residual = self.ode_residual(x)
        return BeamEvaluation(
            x_m=x,
            xi=xi,
            deflection_m=w,
            slope_rad=w1,
            curvature_inv_m=w2,
            third_derivative_inv_m2=w3,
            fourth_derivative_inv_m3=w4,
            bending_moment_nm=moment,
            shear_force_n=shear,
            ode_residual_n_per_m=residual,
        )

    def evaluate_grid(self, x_values_m: Iterable[float]) -> tuple[BeamEvaluation, ...]:
        """Evaluate the oracle across a sequence of physical x coordinates in [0, L]."""
        return tuple(self.evaluate_at(x) for x in x_values_m)
