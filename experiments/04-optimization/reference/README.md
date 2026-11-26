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
- All numeric inputs are parsed into exact `decimal.Decimal` (no binary floating-point epsilon heuristics) under the bounded exact arithmetic policy below.

## Bounded Exact Arithmetic Policy & Context Isolation

To eliminate silent geometric rounding, ambient `decimal.getcontext()` dependence, and unhandled `decimal.Overflow` crashes (REV15-01 through REV15-05), the validator enforces an explicit bounded exact arithmetic policy defined in `nesting_validator/contract.py`:

### 1. Accepted Operational Domain (Canonical `mm` & Counts)

- **Canonical length magnitude**: $|v_{\text{mm}}| \le \text{MAX\_LENGTH\_MM} = 10^9\text{ mm}$ ($1{,}000\text{ km}$) after exact unit conversion (`mm`: $\times 1$, `cm`: $\times 10$, `m`: $\times 1000$, `in`: $\times 25.4$).
- **Canonical fractional scale**: at most $\text{MAX\_SCALE\_MM} = 32$ fractional decimal digits in canonical `mm` (i.e., exact integer multiples of $10^{-32}\text{ mm}$; trailing zeros are canonicalized via `Decimal.as_tuple()` without touching ambient context).
- **Numeric literal length (lexical limit, not a mathematical limit)**: $\text{MAX\_NUMERIC\_STRING\_LENGTH} = 512$ characters per *textual* numeral. It applies uniformly to numeric `str` values in the dict API **and** to every JSON number token (float and integer) read by `load_json_exact`; oversized tokens become `OversizedNumericLiteral` placeholders and are rejected with the same structured violation (`details["literal_length"]`, `details["max_literal_length"]`). Already-constructed `Decimal`/`int` objects are not text and are governed only by the canonical domain below (e.g. `Decimal("1." + "0" * 600)` is exactly `1` and accepted; one extra non-zero fractional digit beyond the scale cap is rejected).
- **Literal exponent representability (REV15-R3-01)**: every textual numeral (dict-API numeric `str`, Python `float` via its `repr`, and JSON float tokens) is constructed by one helper inside a freshly built private context, so ambient traps are never consulted and ambient flags are never set. A numeral is exactly representable only if the decimal library constructs it without a signal **and** its stored exponent (`Decimal(text).as_tuple().exponent`) lies within $\pm\text{MAX\_LITERAL\_EXPONENT} = \pm 999999$ (the `Emin`/`Emax` of the exact contexts). Otherwise it is rejected with the field's code and `details["reason"] == "UNREPRESENTABLE_NUMERIC_LITERAL"`, never rounded, clamped, or truncated. **Zero is not exempt**: `0e1000000`, `-0e9999999999999999999999999999`, and `0e-1000000` are rejected, while `0e999999`, `-0e999999`, and `-0.0` are exactly zero and accepted. JSON tokens that fail become `UnrepresentableNumericLiteral(length)` placeholders. Non-zero numerals within the exponent bound but outside the canonical domain (e.g. `1e999999`) keep the `OUT_OF_ARITHMETIC_DOMAIN` reason. Malformed strings (e.g. `"1e"`) are rejected as invalid numeric values. Already-constructed `Decimal` objects are not text and are governed only by the canonical domain.
- **Integer magnitude**: counts, stage caps, and rotation angles must satisfy $|n| \le 10^{18}$ before their specific caps apply. The guard compares magnitudes only, never formats out-of-domain ints (diagnostics report `bit_length`), and never changes interpreter settings such as `sys.set_int_max_str_digits`.
- **Cardinality & quantity caps**:
  - `MAX_SHEET_SPECS = 100_000`, `MAX_PART_SPECS = 100_000`
  - `MAX_ITEM_QUANTITY = 1_000_000`, `MAX_GUILLOTINE_STAGES = 1_000_000`
  - `MAX_SOLUTION_SHEETS = 100_000`, `MAX_TOTAL_PLACEMENTS = 1_000_000`, `MAX_TOTAL_CUTS = 1_000_000`
- **Out-of-domain rejection**: Any input violating finiteness, magnitude, fractional scale, literal length, or count bounds is rejected before arithmetic with a structured `Violation` (`INVALID_DIMENSIONS`, `INVALID_CONTRACT`, or `INVALID_CUT`, with `details["reason"] == "OUT_OF_ARITHMETIC_DOMAIN"`). Extreme finite values such as `1e999999` never trigger unhandled `decimal.Overflow` or `decimal.Underflow`.

### 2. Precision Sufficiency Proof (`EXACT_GEOMETRY_PRECISION = 120`)

Every accepted operation is performed inside `exact_geometry_context()`, an isolated `localcontext` over a **freshly constructed private `Context`** built on every call from literal parameters (no module-level `Context` template exists, and rebinding `EXACT_GEOMETRY_PRECISION`, `RATIO_METRICS_*`, or `UNIT_TO_MM` has no effect; `UNIT_TO_MM` is a read-only `MappingProxyType` and conversion reads private literal factors) with `prec = 120`, `Emin = -999999`, `Emax = 999999`, and **all rounding/range signals trapped** (`InvalidOperation`, `DivisionByZero`, `Overflow`, `Underflow`, `Subnormal`, `Inexact`, `Rounded`, `Clamped`). Worst-case significant-digit span across the entire accepted domain:

1. **Pre-filtered unit conversion (`to_mm`)**: pre-filter rejects `adj_exp > 9` (guaranteed $|v_{\text{mm}}| \ge 10^{10} > 10^9$ since every unit factor $\ge 1$) and `frac_digits > 35` (guaranteed $> 32$ fractional digits in `mm` since max unit shift is $10^3$). Remaining values have $\le 45$ digits; multiplying by the unit factor (`UNIT_TO_MM[unit]`, $\le 3$ significant digits, `254`) yields $\le 48$ digits.
2. **Linear geometry** (`x0 + eff_w`, `width - right - left`, `b.x0 - a.x1`, `cut.position + kerf`, implicit guillotine projections): $|x| \le 3 \cdot 10^9$ ($\le 10$ integer digits) and scale $\le 32$ fractional digits $\implies \le \mathbf{42}$ significant digits.
3. **Single-rectangle & overlap areas** (`width * height`, `usable_w * usable_h`, `(ov_x1 - ov_x0) * (ov_y1 - ov_y0)`): $|A| \le 9 \cdot 10^{18}$ ($\le 19$ integer digits) and scale $\le 2 \times 32 = 64$ fractional digits $\implies \le \mathbf{83}$ significant digits.
4. **Aggregate area sums** (`check_problem_necessary_conditions` and `LayoutMetrics`): at most $10^5$ specs $\times\ 10^6$ quantity $\times\ 9 \cdot 10^{18}\text{ mm}^2 = 9 \cdot 10^{29}\text{ mm}^2$ ($\le 30$ integer digits) with scale $\le 64$ fractional digits $\implies \le 30 + 64 = \mathbf{94}$ significant digits.
5. **Exponent envelope**: all intermediate exponents lie in $[-64, +30] \subset [-999999, +999999]$.

Because $94 \le 120$ (26 digits of headroom) and `Inexact`/`Rounded` are trapped, **no silent geometric rounding can occur anywhere in parsing, unit conversion, bounds, trim, overlap, kerf, guillotine checks, explicit cuts, or exact `mm^2` area calculations**. Formatting (`format_decimal`) and canonicalization (`canonicalize_decimal`) operate purely on `Decimal.as_tuple()`, so ambient `decimal.getcontext()` precision, rounding mode, and traps neither alter verdicts nor get mutated.

### 3. Separated Ratio Metrics Rounding Policy

Non-terminating ratio divisions (`gross_utilization_ratio`, `usable_utilization_ratio`, `gross_waste_ratio`, `usable_waste_ratio`) execute inside a separate isolated `ratio_metrics_context()` (also freshly constructed per call) with `RATIO_METRICS_PRECISION = 28` significant digits and `RATIO_METRICS_ROUNDING = ROUND_HALF_EVEN` (with `Inexact`/`Rounded` traps disabled and `InvalidOperation`/`DivisionByZero`/`Overflow` trapped). This policy applies **strictly to the four ratio fields**; all geometric validity verdicts and exact `*_mm2` area/waste fields never round.

### 4. Entry Points & Fail-Closed Semantics

The domain bounds above are **provisional oracle limits** chosen so that exactness is provable; they are not manufacturing tolerances, machine capabilities, or fabrication authorization.

- **JSON / dict entry points** (`load_json_exact`, `parse_problem`, `parse_solution`, `validate_payload`, `validate_fixture_dict`, `validate_fixture_file`, CLI): JSON float tokens, numeric strings, and Python `float` values (via their shortest `repr`) are constructed exactly by the isolated literal helper described above; the ambient context's traps and flags are neither consulted nor modified. Any `decimal` signal raised while constructing a literal is reported as a structured violation, never an unhandled exception. JSON number tokens longer than the lexical limit (including integer tokens beyond Python's int-string conversion limit) become `OversizedNumericLiteral` placeholders, and unrepresentable float tokens become `UnrepresentableNumericLiteral` placeholders; both are rejected later by the parsers. Because the loader never raises on numerals, problem-before-solution precedence also holds for tokens inside the solution. Only malformed JSON makes `load_json_exact` raise before validation, so no verdict is produced (fail closed). Generic consumers of `load_json_exact` output must therefore expect `int`, `Decimal`, or one of the two placeholder types for number tokens.
- **Identifier policy (REV15-R3-02)**: the parsers and the direct API share one predicate. An ID (`problem_id`, `solution_id`, `sheet_id`, `part_id`, `sheet_instance_id`, `placement_id`, `cut_id`, and the `sheet_id`/`part_id` references in layouts and placements) is canonical iff it is a non-empty `str` equal to its own `str.strip()`. IDs are **never normalized**: no stripping, case folding, or Unicode normalization. Identity, duplicate detection, stock usage, and reference resolution all compare exact strings, so `"s"` and `" s "` can never be two aliases of one stock item, and `"S1"` does not resolve to `"s1"`. Non-canonical IDs are rejected at every entry point (`INVALID_CONTRACT`, or `INVALID_CUT` for `cut_id`; parser violations carry `details["reason"] == "NON_CANONICAL_ID"`). Internal whitespace (`"sheet A"`) is allowed and preserved verbatim.
- **Direct dataclass entry points** (`validate_problem_spec`, `check_problem_necessary_conditions`, `validate_solution`, `to_mm`): inputs are validated structurally before any set/map insertion or arithmetic, aligned with the parsers: `problem`/`solution` must be `ProblemSpec`/`SolutionSpec`; `sheets`/`parts`/`placements`/`cuts` must be tuples or lists of the corresponding dataclasses; `ProblemSpec.unit`/`SolutionSpec.unit` must be `Unit` members (`INVALID_UNIT`; plain strings such as `"mm"` or `"px"` are rejected even though direct dimensions are already in mm); `problem_id`, `solution_id`, `sheet_id`, `part_id`, `sheet_instance_id`, `placement_id` must be canonical IDs (see the identifier policy) and `cut_id` must be `None` or a canonical ID; `to_mm` rejects a non-`Unit` unit with `INVALID_UNIT` before the zero-value shortcut. Every length is re-checked with `check_mm_domain` (must be a `Decimal` inside the domain; `int`/`float` are rejected), counts/quantities must be non-`bool` integers within caps, `grain` must be a `Grain` member, `guillotine_required`/`allow_rotation` must be `bool`, `trim_mm` must be `TrimBorders`, `rotation_deg` must be a non-`bool` `int` in `{0, 90, 180, 270}`, and explicit cut `orientation` must be a `CutOrientation` member (plain strings are not silently reinterpreted).
- **Invalid problems fail closed**: if `validate_problem_spec` reports any violation, `validate_solution` returns only those problem violations with empty metrics and does not evaluate the solution. Demand (`MISSING_PART`/`EXCESS_PART`), stock, geometric, and metric results derived from an invalid instance would be spurious secondary diagnostics. `check_problem_necessary_conditions` likewise returns problem violations before any area arithmetic. `validate_payload` applies the same precedence: it parses **and** fully validates the problem (contract, physical, arithmetic domain) before interpreting the solution, so an invalid problem yields only its own violations with empty metrics regardless of solution errors.
- **Derived `SheetSpec`/`PartSpec` properties** (`usable_*`, `gross_area_mm2`, `area_mm2`) evaluate under `exact_geometry_context()`; on an out-of-domain dataclass accessed directly (bypassing the validators) they raise the trapped `decimal` signal instead of returning a rounded value.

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
    test_rev15_exact_arithmetic.py
    test_rev15_r2_findings.py
    test_rev15_r3_findings.py
  proposals/
    CCP-0001-provisional-api-changes-r2-r4.md   # PROPOSTO: requires owner decision before merge
```

## Contract Change Proposal (PROPOSTO, not accepted)

The incompatible changes to this provisional public API made between review rounds R2 and R4, and the proposed migration for #16, are recorded in [proposals/CCP-0001-provisional-api-changes-r2-r4.md](proposals/CCP-0001-provisional-api-changes-r2-r4.md). That document has status **PROPOSTO**. It is not an accepted architecture record, does not amend ADR-0002 or ADR-0005, and requires an explicit decision by the human owner before merge.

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
4. **No complete infeasibility prover**: Because the validator is strictly solver-independent, `check_problem_necessary_conditions` checks necessary-only conditions (single-part fit under trim/rotation/grain and gross usable stock area vs. total part area). Geometrically impossible instances whose area and single-part checks pass (`impossible_01`, `impossible_02`, `impossible_06`) intentionally return `[]` from `check_problem_necessary_conditions`; proving infeasibility in general is NP-hard and belongs to exact solvers (#16). Independent mathematical impossibility proofs for all six `impossible_*.json` fixtures are documented in [fixtures/README.md](fixtures/README.md#independent-mathematical-impossibility-proofs).
5. **Bounded exact domain & separated ratio rounding**: Geometric validation, unit conversion, formatting, and `mm^2` area calculations are strictly exact (zero rounding) and isolated from ambient `decimal.getcontext()` within the declared domain (`|v| <= 10^9 mm`, scale `<= 32` decimal places in `mm`, and explicit count caps); inputs outside this domain are rejected with structured `OUT_OF_ARITHMETIC_DOMAIN` violations. Only the four ratio division fields in `LayoutMetrics` (`gross_utilization_ratio`, `usable_utilization_ratio`, `gross_waste_ratio`, `usable_waste_ratio`) round under the separate isolated `ratio_metrics_context()` (`prec=28`, `ROUND_HALF_EVEN`).
6. **Suppressing secondary implicit guillotine errors on overlap/kerf failure**: When a sheet has `OVERLAP` or `KERF_VIOLATION` and `cuts` is omitted, implicit guillotine checking is skipped on that sheet (setting `guillotine_stages_by_sheet[inst_id] = None`) to avoid redundant secondary `GUILLOTINE_VIOLATION` noise.
7. **Uniform per-sheet kerf and no CNC tool-radius / lead-in modeling**: Kerf is modeled as a uniform orthogonal scalar per sheet (`kerf_mm`) using $L_\infty$ separation (`max(gap_x, gap_y) >= kerf_mm`); different X/Y blade widths, CNC bit corner radii, hold-down tabs, and sheet defects/remnants are not modeled.
8. **Symmetric 180° grain / directional pattern distinction**: Grain `"x"` and `"y"` treat 0° and 180° as equivalent (and 90° and 270° as equivalent). One-way directional patterns (e.g., asymmetric veneer/print where 180° is disallowed) must currently be expressed via `allow_rotation=false`.
