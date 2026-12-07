# 02B: MLP PyTorch vs fórmula analítica (issue #12)

Gerado por `run_grid.py`; não editar à mão. Fixtures provisórias da #11; a fórmula continua sendo a referência.

- Relatório: `02b_torch_report.json` sha256 `eab144c9bce0279b6ee7d5db616af0d290fe6073eff9e4da90d05537f50f447d`
- Fixtures #11 sha256 `26b30afd934b7c3df9097dbb2f200cc0989d5fc8c1c83a0c5f6ed3d8e7b6c635`
- Base: `87a33b06e7e52478d64ff67ddbeba316b10afa77`; comando: `python experiments/02-mlp/torch/run_grid.py --out experiments/02-mlp/reports`
- Ambiente: Python 3.11.18, torch 2.15.0+cu132, numpy 2.2.6, CPU, float64, 1 thread
- Tempo total do grid: 335 s; parada por orçamento: False

## Gate didático: NÃO PASSOU

Regra: holdout_in_domain MAE <= 0.1 mm and max <= 0.5 mm for the val-selected run. Selecionado pela val: `h16-d2-standard-s3409` com holdout MAE 0.2211 mm e máx 2.414 mm. Seeds da mesma configuração que passam: 0 de 3.

## Todas as corridas (erro absoluto em mm)

| run | params | val MAE | holdout MAE | holdout RMSE | holdout p95 | holdout máx | extrap MAE | extrap máx | s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| h16-d2-standard-s3407 | 353 | 0.796 | 0.513 | 0.920 | 1.486 | 5.811 | 51.295 | 238.068 | 12 |
| h16-d2-standard-s3408 | 353 | 0.577 | 0.518 | 1.260 | 1.314 | 10.943 | 19.824 | 117.948 | 12 |
| h16-d2-standard-s3409 | 353 | 0.430 | 0.221 | 0.429 | 1.002 | 2.414 | 32.580 | 197.263 | 13 |
| h16-d2-none-s3407 | 353 | 7.327 | 7.086 | 9.346 | 18.519 | 27.406 | 27.540 | 101.620 | 13 |
| h16-d2-none-s3408 | 353 | 3.309 | 3.390 | 5.083 | 12.338 | 17.260 | 29.028 | 192.101 | 13 |
| h16-d2-none-s3409 | 353 | 2.324 | 2.285 | 3.332 | 5.948 | 12.116 | 21.104 | 74.028 | 13 |
| h32-d2-standard-s3407 | 1217 | 0.698 | 0.650 | 2.583 | 1.872 | 24.076 | 30.233 | 285.554 | 17 |
| h32-d2-standard-s3408 | 1217 | 0.661 | 0.725 | 1.438 | 2.215 | 7.973 | 22.001 | 93.893 | 16 |
| h32-d2-standard-s3409 | 1217 | 0.607 | 0.555 | 1.230 | 2.174 | 9.124 | 31.648 | 144.574 | 18 |
| h32-d2-none-s3407 | 1217 | 2.263 | 2.645 | 3.700 | 8.099 | 10.139 | 34.980 | 152.732 | 18 |
| h32-d2-none-s3408 | 1217 | 0.840 | 1.115 | 1.665 | 3.846 | 4.592 | 15.058 | 54.509 | 18 |
| h32-d2-none-s3409 | 1217 | 3.050 | 3.241 | 4.833 | 9.531 | 16.527 | 34.260 | 90.713 | 18 |
| h64-d2-standard-s3407 | 4481 | 0.433 | 0.683 | 3.531 | 0.871 | 33.965 | 26.844 | 270.570 | 25 |
| h64-d2-standard-s3408 | 4481 | 0.755 | 0.705 | 2.048 | 2.313 | 17.651 | 24.758 | 224.022 | 25 |
| h64-d2-standard-s3409 | 4481 | 0.609 | 0.805 | 2.335 | 2.201 | 16.441 | 23.556 | 240.834 | 26 |
| h64-d2-none-s3407 | 4481 | 0.944 | 0.767 | 1.047 | 2.255 | 3.500 | 35.220 | 195.102 | 25 |
| h64-d2-none-s3408 | 4481 | 0.848 | 0.752 | 1.103 | 2.166 | 4.515 | 28.863 | 151.484 | 26 |
| h64-d2-none-s3409 | 4481 | 2.213 | 2.458 | 3.467 | 7.026 | 13.850 | 28.155 | 124.656 | 25 |

## Holdout do selecionado por número de divisórias

| divisórias | n | MAE | máx |
|---:|---:|---:|---:|
| 0 | 11 | 0.249 | 2.414 |
| 1 | 19 | 0.062 | 0.282 |
| 2 | 15 | 0.268 | 1.060 |
| 3 | 15 | 0.436 | 1.176 |
| 4 | 21 | 0.227 | 1.261 |
| 5 | 19 | 0.151 | 0.999 |

## Piores casos do holdout (selecionado)

| largura | espessura | divisórias | vão real | previsto | erro |
|---:|---:|---:|---:|---:|---:|
| 1188.5 | 18.0 | 0 | 1152.500 | 1150.086 | 2.414 |
| 1033.0 | 25.0 | 4 | 176.600 | 175.339 | 1.261 |
| 772.5 | 25.0 | 3 | 161.875 | 163.051 | 1.176 |
| 444.5 | 12.0 | 3 | 96.125 | 97.205 | 1.080 |
| 465.0 | 25.0 | 2 | 121.667 | 120.607 | 1.060 |

## Latência (lote de 1, esta máquina, só diagnóstico)

| caminho | mediana µs | p95 µs |
|---|---:|---:|
| formula | 0.54 | 0.58 |
| numpy_replay | 24.58 | 33.61 |
| torch_model | 25.57 | 39.77 |

Export: não feito (opcional e só com paridade).
