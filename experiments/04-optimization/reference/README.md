# Reference Nesting Contract, Fixtures & Geometric Validator (Issue #15)

> **PROVISIONAL LOCAL FORMAT (`0.1.0-provisional`)**: Per `docs/CONVENTIONS.md`, the JSON fixture format and data structures in this directory are **provisional local formats** for Experiment 04 (`experiments/04-optimization/reference/`). No interoperable cross-experiment manifest is published here prior to contracts #3/#5.
>
> **NO FABRICATION AUTHORIZATION**: Passing geometric validation verifies mathematical constraints on rectangular layouts only. It does **not** authorize automated manufacturing, CNC/saw execution, or structural approval.

## Scope

This package implements a **solver-independent, exact-arithmetic (`decimal.Decimal`) 2D rectangular nesting validator** and a set of provisional local fixtures (feasible, invalid-solution, and impossible-problem cases) covering:

- **Units**: explicit unit declaration (`mm`, `cm`, `m`, `in`) with exact conversion to canonical millimeters (`mm`) and rejection of missing/unknown units (`INVALID_UNIT`).
- **Rectangles & Stock**: sheet dimensions, stock quantity limits (`SHEET_STOCK_EXCEEDED`), part dimensions, and exact demand reconciliation (`MISSING_PART`, `EXCESS_PART`, `UNKNOWN_SHEET`, `UNKNOWN_PART`).
- **Trim Borders (`bordas`) & Sheet Bounds**: physical bounds (`OUT_OF_BOUNDS`) separated from usable inner area `[trim.left, width - trim.right] x [trim.bottom, height - trim.top]` (`BORDER_VIOLATION`).
- **Rotation & Grain (`veio`)**:
  - Discrete orthogonal angles `0`, `90`, `180`, `270` degrees (`INVALID_ROTATION_ANGLE`).
  - `allow_rotation=false` restricts placements to `0` degrees (`ROTATION_FORBIDDEN`).
  - Grain values `"none"`, `"x"` (along unrotated width), `"y"` (along unrotated height); `90`/`270` swaps effective part grain (`GRAIN_MISMATCH`).
- **Overlap & Kerf**:
  - Strict interior rectangle overlap detection (`OVERLAP`).
  - Orthogonal kerf clearance: every non-overlapping pair on the same sheet must satisfy `max(gap_x, gap_y) >= kerf` (`KERF_VIOLATION`), catching both insufficient facing gaps and zero-gap corner touches.
- **Guillotine Constraints (`guilhotina`) & Cuts (`corte inválido`)**:
  - **Implicit structural check** (when `guillotine_required=true` and `cuts` is omitted/`null`): exact recursive separability via maximal parallel kerf-width orthogonal cuts (`GUILLOTINE_VIOLATION`) and minimum stage count check against `max_guillotine_stages` (`GUILLOTINE_STAGE_EXCEEDED`).
  - **Explicit cut-plan verification** (when `cuts` is provided): sequential sub-panel simulation verifying edge-to-edge cuts on active sub-panels, rejecting partial/plunge cuts, out-of-panel cuts, ambiguous cuts, blade/kerf encroachment into parts, and unseparated multi-part leaf panels (`INVALID_CUT`), plus stage limits (`GUILLOTINE_STAGE_EXCEEDED`).
- **Area Is Not Proof of Feasibility**: `check_problem_necessary_conditions` checks necessary-only conditions (single-part fit under grain/rotation/trim and gross usable area vs total part area), while impossible fixtures explicitly include cases where total part area fits inside the sheet yet geometry, kerf, trim, or grain makes packing impossible.

## Coordinate & Unit Conventions

- Origin `(0, 0)` is the **bottom-left** corner of the raw sheet; `x` runs along `width` (`[0, width]`), `y` runs along `height` (`[0, height]`).
- Usable panel region after edge trim: `[trim.left, width - trim.right] x [trim.bottom, height - trim.top]`.
- Internal kerf applies between parts and along internal guillotine cuts (a cut at `position` removes blade band `[position, position + kerf]`).
- All numeric inputs are parsed into exact `decimal.Decimal` (no binary floating-point epsilon heuristics).

## Directory Layout

```text
experiments/04-optimization/reference/
  README.md
  nesting_validator/
    __init__.py
    contract.py
    validator.py
    cli.py
  fixtures/
    README.md
    feasible_*.json
    invalid_*.json
    impossible_*.json
  tests/
    test_validator.py
    test_fixtures.py
```

## Reproducible Local Commands (CPU-only, stdlib-only)

Run from the repository root:

```powershell
# Run full unit + fixture test suite with stdlib unittest
python -m unittest discover -s experiments/04-optimization/reference/tests -v

# Optional: run with pytest if installed in the environment
pytest experiments/04-optimization/reference/tests -v

# Validate all provisional fixtures against their expected verdicts and error codes
python experiments/04-optimization/reference/nesting_validator/cli.py validate-fixtures experiments/04-optimization/reference/fixtures

# Validate a single provisional fixture
python experiments/04-optimization/reference/nesting_validator/cli.py validate-fixture experiments/04-optimization/reference/fixtures/feasible_01_basic_guillotine_kerf.json --check-expected
```

## Known Scope Boundaries & Actual Gaps

The following limitations are intentionally documented so downstream solvers (#16) and reviewers do not over-assume guarantees beyond what is implemented:

1. **Provisional local contract only (`0.1.0-provisional`)**: No cross-experiment interoperable manifest or JSON Schema file is published here prior to contracts #3/#5. Unknown optional keys in JSON objects (e.g., extra metadata fields or typos in optional keys inside `trim`) are silently ignored rather than rejected as strict schema errors.
2. **Rectangles & orthogonal rotations only**: Only axis-aligned 2D rectangles with discrete rotations `{0, 90, 180, 270}` are supported. Non-rectangular polygons, circular cutouts, curved CNC toolpaths, and arbitrary angles are out of scope.
3. **Separation-only explicit cuts (non-exact / free-trim semantics)**: Explicit cut-plan validation (`_validate_explicit_cuts`) verifies that every cut spans an active sub-panel edge-to-edge without slicing placed parts and that every resulting leaf sub-panel contains at most one placement. It does **not** require final waste-trimming ("head/tail") cuts to reduce a single-part leaf panel down to the exact bounding box of that part; therefore, observed stage counts measure part-separation stages rather than exact-dimension panel-saw finishing stages.
4. **No complete infeasibility prover**: Because the validator is strictly solver-independent, `check_problem_necessary_conditions` checks necessary-only conditions (single-part fit under trim/rotation/grain and gross usable stock area vs. total part area). Geometrically impossible instances whose area and single-part checks pass (`impossible_01`, `impossible_02`, `impossible_06`) intentionally return `[]` from `check_problem_necessary_conditions`; proving infeasibility in general is NP-hard and belongs to exact solvers (#16).
5. **Global `decimal.Context` precision on division metrics**: All geometric comparisons (bounds, trim, overlap, kerf, guillotine cuts) use exact addition/subtraction/multiplication with zero rounding, so validity verdicts are independent of floating-point epsilon. However, ratio fields in `LayoutMetrics` (`gross_utilization_ratio`, `usable_utilization_ratio`, `gross_waste_ratio`, `usable_waste_ratio`) divide `Decimal` values under Python's active `decimal.getcontext()` precision (default 28 significant digits) rather than an isolated `localcontext`.
6. **Suppressing secondary implicit guillotine errors on overlap/kerf failure**: When a sheet has `OVERLAP` or `KERF_VIOLATION` and `cuts` is omitted, implicit guillotine checking is skipped on that sheet (setting `guillotine_stages_by_sheet[inst_id] = None`) to avoid redundant secondary `GUILLOTINE_VIOLATION` noise.
7. **Uniform per-sheet kerf and no CNC tool-radius / lead-in modeling**: Kerf is modeled as a uniform orthogonal scalar per sheet (`kerf_mm`) using $L_\infty$ separation (`max(gap_x, gap_y) >= kerf_mm`); different X/Y blade widths, CNC bit corner radii, hold-down tabs, and sheet defects/remnants are not modeled.
8. **Symmetric 180° grain / directional pattern distinction**: Grain `"x"` and `"y"` treat 0° and 180° as equivalent (and 90° and 270° as equivalent). One-way directional patterns (e.g., asymmetric veneer/print where 180° is disallowed) must currently be expressed via `allow_rotation=false`.
