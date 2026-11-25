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
