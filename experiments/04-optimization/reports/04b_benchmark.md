# 04B: heurísticas vs solver exato de nesting (#16)

- Contrato: `0.2.0-provisional` (PROVISIONAL_LOCAL_ONLY); validador #15 como oráculo.
- Orçamento: **2 s por método por instância** (mesmo para todos), CPU, seed 0.
- Validador #15: `0.2.0-provisional` @ `c7802dfb54b251a013239fa193a9f4643a413c5c`.
- Git SHA: `65a967266816353100e05e7b7859868898933217`; Python 3.11.18; wall 15.47 s.
- Comando: `python experiments/04-optimization/solvers/benchmark.py --time-limit 2 --out experiments/04-optimization/reports/`
- Instâncias: 11 fixtures da #15 (5 feasible, 6 impossible) + suíte sintética semeada {"tiny": 10, "small": 10, "medium": 6, "large": 4}.
- LB de chapas é só por área (condição necessária): nunca prova viabilidade.

## Resumo por método

| método | soluções válidas | OPTIMAL | INFEASIBLE provado | UNKNOWN | timeout | fallback | chapas (instâncias comuns) | desperdício bruto mm² (comuns) | gap médio vs LB | tempo total s |
|---|---|---|---|---|---|---|---|---|---|---|
| first_fit | 33/41 | 9 | 0 | 8 | 0 | 0 | 73 (33) | 71364246 | 0.1365 | 0.081 |
| guillotine | 35/41 | 13 | 0 | 6 | 0 | 0 | 70 (33) | 65091746 | 0.093 | 2.123 |
| exact | 35/41 | 24 | 6 | 0 | 4 | 12 | 70 (33) | 64531746 | 0.093 | 13.113 |

Nenhuma solução aceita tem violações: todas foram revalidadas por `validate_solution` e por `validate_payload` no dict cru.

## Por instância

| instância | esperado | LB | first_fit | guillotine | exact |
|---|---|---|---|---|---|
| feasible_01_basic_guillotine_kerf | feasible | 1 | OPTIMAL 1 (0.00s) | OPTIMAL 1 (0.01s) | OPTIMAL 1 (0.01s) |
| feasible_02_multi_sheet_rotation_grain | feasible | 1 | OPTIMAL 1 (0.00s) | OPTIMAL 1 (0.01s) | OPTIMAL 1 (0.01s) |
| feasible_03_non_guillotine_pinwheel_cnc | feasible | 1 | UNKNOWN - (0.00s) | OPTIMAL 1 (0.01s) | OPTIMAL 1 (0.01s) |
| feasible_04_unit_conversion_cm_and_in | feasible | 1 | OPTIMAL 1 (0.00s) | OPTIMAL 1 (0.00s) | OPTIMAL 1 (0.00s) |
| feasible_05_zero_kerf_exact_fit | feasible | 1 | UNKNOWN - (0.00s) | OPTIMAL 1 (0.00s) | OPTIMAL 1 (0.00s) |
| impossible_01_area_fits_geometry_fails | impossible | 1 | UNKNOWN - (0.00s) | UNKNOWN - (0.00s) | INFEASIBLE - (0.00s) |
| impossible_02_kerf_makes_exact_tiling_impossible | impossible | 1 | UNKNOWN - (0.00s) | UNKNOWN - (0.00s) | INFEASIBLE - (0.00s) |
| impossible_03_trim_borders_shrink_usable_area | impossible | 1 | UNKNOWN - (0.00s) | UNKNOWN - (0.00s) | INFEASIBLE - (0.00s) |
| impossible_04_grain_blocks_only_fitting_orientation | impossible | 1 | UNKNOWN - (0.00s) | UNKNOWN - (0.00s) | INFEASIBLE - (0.00s) |
| impossible_05_insufficient_stock_area | impossible | - | UNKNOWN - (0.00s) | UNKNOWN - (0.00s) | INFEASIBLE - (0.00s) |
| impossible_06_pinwheel_only_non_guillotine | impossible | 1 | UNKNOWN - (0.00s) | UNKNOWN - (0.00s) | INFEASIBLE - (0.04s) |
| gen_tiny_000 | - | 1 | FEASIBLE 1 (0.00s) | FEASIBLE 1 (0.01s) | OPTIMAL 1 (0.18s) |
| gen_tiny_001 | - | 1 | FEASIBLE 1 (0.00s) | FEASIBLE 1 (0.01s) | OPTIMAL 1 (0.11s) |
| gen_tiny_002 | - | 1 | OPTIMAL 1 (0.00s) | OPTIMAL 1 (0.01s) | OPTIMAL 1 (0.01s) |
| gen_tiny_003 | - | 1 | FEASIBLE 1 (0.00s) | FEASIBLE 1 (0.01s) | OPTIMAL 1 (0.03s) |
| gen_tiny_004 | - | 1 | FEASIBLE 1 (0.00s) | FEASIBLE 1 (0.01s) | OPTIMAL 1 (0.02s) |
| gen_tiny_005 | - | 1 | FEASIBLE 1 (0.00s) | FEASIBLE 1 (0.01s) | OPTIMAL 1 (0.01s) |
| gen_tiny_006 | - | 1 | OPTIMAL 1 (0.00s) | OPTIMAL 1 (0.01s) | OPTIMAL 1 (0.01s) |
| gen_tiny_007 | - | 1 | FEASIBLE 1 (0.00s) | FEASIBLE 1 (0.01s) | OPTIMAL 1 (0.23s) |
| gen_tiny_008 | - | 1 | OPTIMAL 1 (0.00s) | OPTIMAL 1 (0.01s) | OPTIMAL 1 (0.01s) |
| gen_tiny_009 | - | 1 | FEASIBLE 1 (0.00s) | FEASIBLE 1 (0.01s) | OPTIMAL 1 (0.02s) |
| gen_small_000 | - | 1 | FEASIBLE 2 (0.00s) | FEASIBLE 2 (0.02s) | FEASIBLE 2 (2.04s T) |
| gen_small_001 | - | 1 | FEASIBLE 1 (0.00s) | FEASIBLE 1 (0.01s) | OPTIMAL 1 (0.31s) |
| gen_small_002 | - | 1 | FEASIBLE 2 (0.00s) | FEASIBLE 2 (0.01s) | FEASIBLE 2 (2.00s TF) |
| gen_small_003 | - | 1 | FEASIBLE 1 (0.00s) | FEASIBLE 1 (0.01s) | OPTIMAL 1 (0.17s) |
| gen_small_004 | - | 1 | FEASIBLE 1 (0.00s) | FEASIBLE 1 (0.02s) | OPTIMAL 1 (1.87s) |
| gen_small_005 | - | 1 | FEASIBLE 2 (0.00s) | FEASIBLE 2 (0.02s) | FEASIBLE 2 (2.00s T) |
| gen_small_006 | - | 1 | FEASIBLE 2 (0.00s) | FEASIBLE 2 (0.01s) | OPTIMAL 2 (0.11s) |
| gen_small_007 | - | 1 | FEASIBLE 2 (0.00s) | OPTIMAL 1 (0.02s) | OPTIMAL 1 (0.02s) |
| gen_small_008 | - | 1 | FEASIBLE 2 (0.00s) | FEASIBLE 1 (0.02s) | FEASIBLE 1 (2.01s TF) |
| gen_small_009 | - | 1 | OPTIMAL 1 (0.00s) | OPTIMAL 1 (0.02s) | OPTIMAL 1 (0.02s) |
| gen_medium_000 | - | 3 | FEASIBLE 4 (0.00s) | FEASIBLE 4 (0.10s) | FEASIBLE 4 (0.10s F) |
| gen_medium_001 | - | 3 | FEASIBLE 4 (0.00s) | OPTIMAL 3 (0.06s) | OPTIMAL 3 (0.07s F) |
| gen_medium_002 | - | 3 | OPTIMAL 3 (0.00s) | OPTIMAL 3 (0.04s) | OPTIMAL 3 (0.04s F) |
| gen_medium_003 | - | 1 | FEASIBLE 1 (0.00s) | FEASIBLE 1 (0.04s) | FEASIBLE 1 (0.04s F) |
| gen_medium_004 | - | 3 | OPTIMAL 3 (0.00s) | OPTIMAL 3 (0.08s) | OPTIMAL 3 (0.08s F) |
| gen_medium_005 | - | 2 | FEASIBLE 3 (0.00s) | FEASIBLE 3 (0.06s) | FEASIBLE 3 (0.07s F) |
| gen_large_000 | - | 5 | FEASIBLE 6 (0.01s) | FEASIBLE 6 (0.27s) | FEASIBLE 6 (0.28s F) |
| gen_large_001 | - | 3 | FEASIBLE 4 (0.01s) | FEASIBLE 4 (0.23s) | FEASIBLE 4 (0.22s F) |
| gen_large_002 | - | 8 | FEASIBLE 9 (0.01s) | FEASIBLE 9 (0.48s) | FEASIBLE 9 (0.49s F) |
| gen_large_003 | - | 6 | FEASIBLE 7 (0.01s) | FEASIBLE 7 (0.48s) | FEASIBLE 7 (0.49s F) |

Legenda: `STATUS chapas (tempo, T=timeout, F=fallback heurístico)`.

