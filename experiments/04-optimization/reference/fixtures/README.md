# Provisional Local Nesting Fixtures (`0.2.0-provisional`)

> **PROVISIONAL LOCAL FORMAT**: Per `docs/CONVENTIONS.md`, these fixtures use a local provisional JSON schema (`format_status: "PROVISIONAL_LOCAL_ONLY"`, `interoperable_manifest: false`) valid until shared contracts #3/#5 are established.

## Fixture Catalog

### Feasible (`feasible_*.json`)
- `feasible_01_basic_guillotine_kerf.json`: MDF 2750x1830 mm sheet with 10 mm trim borders, 4 mm kerf, `x` grain, mixed allowed/forbidden rotations, and explicit 2-stage guillotine cuts.
- `feasible_02_multi_sheet_rotation_grain.json`: 2-sheet layout with `y`-grain parts rotated 90°/270° onto `x`-grain stock, verified by implicit guillotine separability.
- `feasible_03_non_guillotine_pinwheel_cnc.json`: 5-part pinwheel layout with 3 mm kerf where `guillotine_required=false`.
- `feasible_04_unit_conversion_cm_and_in.json`: Problem declared in `cm` and candidate solution in `mm`, verifying exact `Decimal` unit conversion.
- `feasible_05_zero_kerf_exact_fit.json`: Zero-kerf, zero-trim exact tiling (100% utilization) with explicit 2-stage guillotine cuts.

### Invalid Candidate Solutions (`invalid_*.json`)
- `invalid_01_overlap.json`: Strict interior overlap (`OVERLAP`).
- `invalid_02_out_of_bounds.json`: Part exceeds physical sheet boundary (`OUT_OF_BOUNDS`).
- `invalid_03_border_trim_violation.json`: Part inside physical sheet but encroaching on trim border (`BORDER_VIOLATION`).
- `invalid_04_rotation_forbidden.json`: Non-zero rotation when `allow_rotation=false` (`ROTATION_FORBIDDEN`).
- `invalid_05_grain_mismatch.json`: Allowed rotation causes effective part grain to conflict with sheet grain (`GRAIN_MISMATCH`).
- `invalid_06_kerf_violation_adjacent.json`: Adjacent parts separated by 2 mm when kerf is 4 mm (`KERF_VIOLATION`).
- `invalid_07_kerf_violation_corner_touch.json`: Diagonally adjacent parts touching at a corner with 4 mm kerf (`KERF_VIOLATION`).
- `invalid_08_guillotine_pinwheel.json`: 5-part pinwheel on a sheet with `guillotine_required=true` (`GUILLOTINE_VIOLATION`).
- `invalid_09_invalid_cut_slices_part.json`: Explicit guillotine cut whose kerf band encroaches into a placed part (`INVALID_CUT`).
- `invalid_10_invalid_cut_partial_plunge.json`: Partial/plunge cut whose `panel_box` does not match an active edge-to-edge sub-panel (`INVALID_CUT`).
- `invalid_11_guillotine_stage_exceeded.json`: 3-stage guillotine layout on a sheet limited to 2 stages (`GUILLOTINE_STAGE_EXCEEDED`).
- `invalid_12_invalid_unit.json`: Unsupported measurement unit `"px"` (`INVALID_UNIT`).
- `invalid_13_missing_and_excess_parts.json`: Missing copy of one part and extra copy of another (`MISSING_PART`, `EXCESS_PART`).

### Impossible Problems (`impossible_*.json`)
All impossible fixtures demonstrate why total part area alone cannot prove feasibility (and include concrete candidate attempts that fail validation with exact error codes):
- `impossible_01_area_fits_geometry_fails.json`: Two 600x600 parts on a single 1000x1000 sheet (area 720,000 <= 1,000,000 mm², geometrically impossible; necessary-only check returns `[]`, candidate attempt triggers `OVERLAP`).
- `impossible_02_kerf_makes_exact_tiling_impossible.json`: Two 500x500 parts on a 1000x500 sheet with 4 mm kerf (fits at kerf=0, impossible at kerf=4; necessary-only check returns `[]`, candidate attempt triggers `KERF_VIOLATION`).
- `impossible_03_trim_borders_shrink_usable_area.json`: 980x500 part on a 1000x600 sheet with 15 mm trim borders (usable 970x570; necessary-only check and candidate attempt both trigger `BORDER_VIOLATION`).
- `impossible_04_grain_blocks_only_fitting_orientation.json`: 800x400 `y`-grain part on a 1000x500 `x`-grain sheet (0° violates grain, 90° exceeds height; necessary-only check and candidate attempt both trigger `GRAIN_MISMATCH`).
- `impossible_05_insufficient_stock_area.json`: Three 500x400 parts on a single 1000x500 sheet (600,000 > 500,000 mm²; necessary-only check and 2-sheet candidate attempt both trigger `SHEET_STOCK_EXCEEDED`).
- `impossible_06_pinwheel_only_non_guillotine.json`: Four 600x400 arms plus one 200x200 center on a 1000x1000 sheet (100% area exact pinwheel tiling exists only without guillotine; necessary-only check returns `[]`, candidate attempt triggers `GUILLOTINE_VIOLATION`).

## Independent Mathematical Impossibility Proofs

Each `impossible_*.json` fixture carries `expected_problem_feasible: false`. Because `check_problem_necessary_conditions` is intentionally a necessary-only check (not a complete NP-hard infeasibility prover), the independent mathematical proofs below establish that **no valid solution exists** for each of the six problems under the provisional contract rules.

### Proof 01 — `impossible_01_area_fits_geometry_fails.json`

- **Instance**: One $1000 \times 1000\text{ mm}$ sheet (`quantity = 1`, `kerf = 0`, `trim = 0`, `grain = none`); two $600 \times 600\text{ mm}$ squares (`allow_rotation = true`).
- **Area check**: Required part area $2 \times 360{,}000 = 720{,}000 \le 1{,}000{,}000\text{ mm}^2$ (area fits; necessary-only check returns `[]`).
- **Proof**: Every rotation in $\{0^\circ, 90^\circ, 180^\circ, 270^\circ\}$ preserves the $600 \times 600$ dimensions. Let the two placed rectangles be $R_1 = [x_1, x_1 + 600] \times [y_1, y_1 + 600]$ and $R_2 = [x_2, x_2 + 600] \times [y_2, y_2 + 600]$ inside $[0, 1000]^2$. Strict interior disjointness of two axis-aligned rectangles requires separation along at least one axis:
  - Separation along $X$ implies either $x_1 + 600 \le x_2$ or $x_2 + 600 \le x_1$. Combined with $0 \le x_i$ and $x_i + 600 \le 1000$, this yields $600 + 600 = 1200 \le 1000$, a contradiction.
  - Separation along $Y$ symmetrically requires $600 + 600 = 1200 \le 1000$, a contradiction.
- **Conclusion**: Impossible even without guillotine constraints (`guillotine_required = false`).

### Proof 02 — `impossible_02_kerf_makes_exact_tiling_impossible.json`

- **Instance**: One $1000 \times 500\text{ mm}$ sheet (`quantity = 1`, `kerf = 4 mm`, `trim = 0`); two $500 \times 500\text{ mm}$ squares (`allow_rotation = true`).
- **Area check**: Required part area $2 \times 250{,}000 = 500{,}000 = 500{,}000\text{ mm}^2$ (exact fit at `kerf = 0`; necessary-only check returns `[]`).
- **Proof**: Rotation preserves $500 \times 500$. Non-overlapping placement with orthogonal kerf $k = 4\text{ mm}$ requires $\max(\text{gap}_x, \text{gap}_y) \ge 4$:
  - If $\text{gap}_y \ge 4$, the two parts span at least $500 + 4 + 500 = 1004\text{ mm}$ vertically, exceeding sheet height $500\text{ mm}$.
  - If $\text{gap}_x \ge 4$, the two parts span at least $500 + 4 + 500 = 1004\text{ mm}$ horizontally, exceeding sheet width $1000\text{ mm}$.
- **Conclusion**: Impossible even without guillotine constraints.

### Proof 03 — `impossible_03_trim_borders_shrink_usable_area.json`

- **Instance**: One $1000 \times 600\text{ mm}$ sheet (`quantity = 1`, `trim = {left: 15, right: 15, top: 15, bottom: 15} mm`); one $980 \times 500\text{ mm}$ part (`allow_rotation = true`).
- **Area check**: Usable region is $[15, 985] \times [15, 585]$ with usable dimensions $970 \times 570\text{ mm}$ and usable area $552{,}900\text{ mm}^2 \ge 490{,}000\text{ mm}^2$ (area fits, raw sheet fits).
- **Proof**: Only discrete orthogonal rotations $\{0^\circ, 90^\circ, 180^\circ, 270^\circ\}$ are allowed:
  - At $0^\circ$ or $180^\circ$, effective part width is $980 > 970$ (usable width).
  - At $90^\circ$ or $270^\circ$, effective part height is $980 > 570$ (usable height).
- **Conclusion**: No single-part placement fits inside the usable trim box; impossible (also caught by `check_problem_necessary_conditions` with `BORDER_VIOLATION`).

### Proof 04 — `impossible_04_grain_blocks_only_fitting_orientation.json`

- **Instance**: One $1000 \times 500\text{ mm}$ sheet (`quantity = 1`, `grain = x`, `trim = 0`); one $800 \times 400\text{ mm}$ part (`grain = y`, `allow_rotation = true`).
- **Proof**: Evaluate all four discrete rotations:
  - At $0^\circ$ or $180^\circ$, effective part grain remains `y` $\neq$ sheet grain `x` (violates `GRAIN_MISMATCH`).
  - At $90^\circ$ or $270^\circ$, effective part grain becomes `x` (compatible), but effective height is $800 > 500$ (violates `OUT_OF_BOUNDS`).
- **Conclusion**: Every discrete rotation violates a mandatory constraint; impossible (also caught by `check_problem_necessary_conditions` with `GRAIN_MISMATCH`).

### Proof 05 — `impossible_05_insufficient_stock_area.json`

- **Instance**: One $1000 \times 500\text{ mm}$ sheet (`quantity = 1`, `trim = 0`, total available usable area $500{,}000\text{ mm}^2$); three $500 \times 400\text{ mm}$ parts (`quantity = 3`, total required area $3 \times 200{,}000 = 600{,}000\text{ mm}^2$).
- **Proof**: Valid placements on the single available sheet are pairwise interior-disjoint subsets of $[0, 1000] \times [0, 500]$. By additivity and monotonicity of 2D area, any valid layout must satisfy $\sum_{i=1}^{3} \text{area}(P_i) \le \text{area}(S)$. Since $600{,}000 > 500{,}000\text{ mm}^2$, no valid packing exists regardless of orientation, kerf, or guillotine rules.
- **Conclusion**: Impossible (also caught by `check_problem_necessary_conditions` with `SHEET_STOCK_EXCEEDED`).

### Proof 06 — `impossible_06_pinwheel_only_non_guillotine.json`

- **Instance**: One $1000 \times 1000\text{ mm}$ sheet (`quantity = 1`, `kerf = 0`, `trim = 0`, `guillotine_required = true`); four $600 \times 400\text{ mm}$ parts (area $240{,}000\text{ mm}^2$ each) and one $200 \times 200\text{ mm}$ part (area $40{,}000\text{ mm}^2$), all with `allow_rotation = true`, `grain = none`.
- **Area check**: Total part area $= 4 \times 240{,}000 + 40{,}000 = 1{,}000{,}000\text{ mm}^2 = \text{sheet area}$ (necessary-only check returns `[]`).
- **Proof**:
  1. Because total part area equals total sheet area and placed parts have pairwise disjoint interiors inside the sheet, **every** valid layout tiles the entire $1000 \times 1000$ sheet with zero uncovered (waste) area.
  2. Therefore, no waste-trimming cut can remove a strictly positive empty strip, and any first edge-to-edge guillotine cut must partition the sheet into two non-empty sub-rectangles, each tiled exactly by a non-empty subset of the five parts.
  3. Suppose the first guillotine cut is vertical at $x = c \in (0, 1000)$, splitting the sheet into a left panel $c \times 1000$ and a right panel $(1000 - c) \times 1000$. By left-right reflection symmetry, assume the smaller side is on the left: $0 < c \le 500$.
  4. Because the tiling has zero waste, the bottom edge $[0, c] \times \{0\}$ of the left panel is tiled edge-to-edge by horizontal sides of placed parts, each having length in $\{200, 400, 600\}$. Thus $c$ is a positive integer linear combination of $\{200, 400, 600\}$, so $c$ is a multiple of $200$ with $0 < c \le 500$, leaving only $c \in \{200, 400\}$.
  5. Hence the area of the left panel is $1000c \in \{200{,}000,\ 400{,}000\}\text{ mm}^2$.
  6. Since the guillotine cut cannot intersect any part interior, the left panel must be tiled exactly by $n \in \{0, 1, 2, 3, 4\}$ copies of $600 \times 400$ and $m \in \{0, 1\}$ copy of $200 \times 200$, giving area $240{,}000n + 40{,}000m$.
  7. Dividing by $40{,}000\text{ mm}^2$ yields $6n + m \in \{5, 10\}$ with $n \in \{0, 1, 2, 3, 4\}$ and $m \in \{0, 1\}$. Checking every value of $n$:
     - $n = 0 \implies 6n + m \in \{0, 1\}$,
     - $n = 1 \implies 6n + m \in \{6, 7\}$,
     - $n = 2 \implies 6n + m \in \{12, 13\}$,
     - $n \ge 3 \implies 6n + m \ge 18$.
     Neither $5$ nor $10$ belongs to $\{6n + m : n \in \{0,\dots,4\},\ m \in \{0, 1\}\}$ — a contradiction.
  8. By $90^\circ$ symmetry of the $1000 \times 1000$ square and rotation-invariant parts, the exact same argument rules out a first horizontal guillotine cut $y = c \in (0, 1000)$.
- **Conclusion**: No guillotine-separable layout exists. (The pinwheel candidate included in the fixture is a non-guillotine witness showing that a tiling exists when `guillotine_required = false`, but this impossibility proof does not depend on that specific witness.)
