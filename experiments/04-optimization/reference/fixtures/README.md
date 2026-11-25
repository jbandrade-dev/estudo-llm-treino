# Provisional Local Nesting Fixtures (`0.1.0-provisional`)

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
