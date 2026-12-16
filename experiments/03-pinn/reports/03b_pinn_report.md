# 03B (#14): PINN e baseline supervisionado, viga Euler–Bernoulli biapoiada

Base: `798924f13b09f976e51ab01ffecf5d51fbc54ecf` · schema `engmath.03b.pinn_report/1` · CPU float64, sem GPU.

Problema adimensional da #13: ŵ''''(ξ) = 1, ŵ = ŵ'' = 0 em ξ = 0 e 1. A rede prevê v = ŵ/(5/384) (pico 1) com entrada s = 2ξ − 1; tudo abaixo está em unidades de ŵ. Treino nos 64 pontos de colocação da malha padrão da #13; avaliação em eval.xi (100 pontos médios, disjunta) e numa segunda malha disjunta (257 Lobatto interiores). Gate didático proposto no roadmap: L2 relativo ≤ 1%, exigido em todas as sementes (sem seleção de semente nem de hiperparâmetro pela avaliação).

| Variante | L2 rel. em eval.xi (mín / mediana / máx) | pior L2 (2 malhas + casos SI) | resíduo RMS máx | resíduo máx | \|ŵ\| no apoio máx | \|ŵ''\| no apoio máx | gate (todas as sementes) |
|---|---|---|---|---|---|---|---|
| `pinn_penalty` | 4.00e-06 / 4.09e-06 / 5.38e-06 | 5.43e-06 | 1.30e-03 | 1.01e-02 | 1.2e-08 | 1.4e-06 | PASSA |
| `pinn_hard_bc` | 2.32e-07 / 9.88e-07 / 1.54e-06 | 1.54e-06 | 6.45e-04 | 4.75e-03 | 5.8e-18 | 1.2e-17 | PASSA |
| `supervised_mlp` | 1.68e-04 / 5.38e-04 / 6.66e-04 | 1.55e-03 | 8.53e+00 | 2.70e+01 | 3.8e-05 | 9.8e-02 | PASSA |

Resíduo = ŵ'''' − 1 = (E·I·w'''' − q)/q em eval.xi. Os valores de contorno com sinal estão em cada run.

## Custo (CPU, 1 thread; tempo de parede, não reprodutível bit a bit)

| Run | treino (s) | passos (Adam + L-BFGS) | inferência NumPy com derivadas até 4ª (µs/ponto) |
|---|---|---|---|
| `pinn_penalty` s3407 | 14.2 | 3500 | 9.39 |
| `pinn_penalty` s3408 | 12.6 | 3500 | 10.16 |
| `pinn_penalty` s3409 | 14.0 | 3500 | 9.83 |
| `pinn_hard_bc` s3407 | 11.6 | 3453 | 10.79 |
| `pinn_hard_bc` s3408 | 11.8 | 3500 | 9.90 |
| `pinn_hard_bc` s3409 | 13.3 | 3500 | 11.76 |
| `supervised_mlp` s3407 | 1.8 | 3500 | 10.19 |
| `supervised_mlp` s3408 | 1.7 | 3482 | 9.61 |
| `supervised_mlp` s3409 | 1.7 | 3409 | 9.94 |
| oráculo analítico (#13), só ŵ | — | — | 0.20 |

## Leitura

- Gate (L2 ≤ 1% em todas as sementes): pinn_penalty PASSA, pinn_hard_bc PASSA, supervised_mlp PASSA. Pior L2 em malhas e casos SI: penalidade 5.4e-06, fronteira forte 1.5e-06, supervisionado 1.6e-03.
- Fronteira forte: |ŵ| e |ŵ''| nos apoios até 6e-18 e 1e-17 (arredondamento). Penalidade: até 1e-08 e 1e-06, pequeno mas não nulo, e depende de λ_bc.
- Supervisionado: resíduo RMS até 8.5 e máximo 27 (em unidades de q), contra 1.3e-03 nas PINNs; |ŵ''| no apoio até 9.8e-02 (pico analítico 1/8). L2 sozinho não separa os métodos, por isso resíduo e contorno vêm sempre ao lado.
- Os casos SI carregados (in_domain e ood_parametric) reproduzem o L2 adimensional, como esperado: todos colapsam na mesma curva ŵ(ξ). O caso de carga zero é NOT_APPLICABLE_ZERO_LOAD (saída exatamente zero, L2 relativo indefinido).
- As perdas finais do torch (autograd aninhado) coincidem com a recomputação NumPy (modo Taylor, implementação independente das derivadas) em todos os runs; validate_report confere com tolerância 1e-6.

## Limitações

- Um único problema adimensional: não há holdout de física (#13 README). 'ood_parametric' só muda a escala; carga não uniforme, outros apoios ou EI variável não foram medidos.
- L2 discreto sem pesos de quadratura (métrica da #13). Gate didático, não critério de engenharia; resultado positivo aqui não aprova modelo para uso.
- Hiperparâmetros fixados antes do treino (1-32-32-1 tanh, Adam 3000 passos lr 1e-3 + L-BFGS ≤ 500, λ_bc = 1, 3 sementes); sem busca e sem seleção pela avaliação.
- Não aplicar a MDF nem usar como certificação estrutural (hipóteses EB-H1..H6 da #13).
- Tempos de treino e latência são de parede neste contêiner; não comparáveis entre máquinas.

## Reprodução

```
python experiments/03-pinn/model/run_experiment.py
python experiments/03-pinn/model/run_experiment.py --validate-only
python tests/ci/ci_runner.py --mode all
```
