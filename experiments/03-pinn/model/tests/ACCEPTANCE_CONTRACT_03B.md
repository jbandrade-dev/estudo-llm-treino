# Contrato de aceitação 03B (issue #14): PINN e baseline supervisionado

> Contrato de aceitação escrito por sessão independente do executor, antes da implementação (base `798924f`). Os testes ao lado são a forma executável deste contrato e não devem ser editados pelo executor: mudança de contrato se pede à sessão de testes ou ao proprietário. Passar nos testes não aprova modelo, não autoriza fabricação nem merge.

Teste: `experiments/03-pinn/model/tests/test_acceptance_03b.py` (23 testes: 20 sem torch, que rodam no CI; 3 com torch, pulados no CI). Oráculo: referência da #13 (solução analítica Euler–Bernoulli, malhas, métricas) e diferenças finitas calculadas no próprio teste. Resultado negativo válido passa: o gate é conferido por coerência, não exigido.

## Interface (pacote `model` em `experiments/03-pinn/`)
- `model.report_check` (sem torch): `validate_report(path) -> list[str]` (vazia = OK; nunca levanta por conteúdo ruim) e `replay(run, xi) -> (w, d1, d2, d3, d4)` em unidades de ŵ(ξ) adimensional, aceitando ξ = 0 e 1.
- `model.pinn_torch.train_variant(variant, *, seed, max_steps) -> run`.
- Relatório `experiments/03-pinn/reports/03b_pinn_report.json`, JSON estrito: `schema_version == "engmath.03b.pinn_report/1"`, `fixture_sha256`, `grid` (exatamente as chaves de configuração de malha da #13), `gate == {"metric": "rel_l2", "threshold": 0.01}`, `runs[]` e `cases[]`.
- Cada run: `variant` em `pinn_penalty | pinn_hard_bc | supervised_mlp`, `seed`, `params`, `train_xi`, `eval {xi, w_hat_pred}`, `metrics {rel_l2, max_abs_error, residual_rms, residual_max, bc {w_0, w_1, d2_0, d2_1}}`, `losses`, `gate_passed`, `steps`, `elapsed_s`.
- Cada case: `case_id`, `variant`, `seed`, `status` (`EVALUATED` ou `NOT_APPLICABLE_ZERO_LOAD`), `rel_l2_m`.

## Gates
1. Três variantes, as mesmas três sementes ou mais em cada uma, sem corrida duplicada.
2. Perdas monitoradas separadamente: `pinn_penalty` tem `residual` e `bc`; `pinn_hard_bc` tem `residual`; `supervised_mlp` tem `data`. Finitas e não negativas.
3. Orçamento CPU: `elapsed_s <= 900` por corrida e soma <= 3600.
4. Malhas separadas: `eval.xi` é a malha de avaliação reconstruída pela #13; `train_xi` tem pelo menos 8 pontos em [0, 1], a `min_separation_xi` ou mais de qualquer ponto de avaliação.
5. Reprodutibilidade: o replay NumPy reproduz `w_hat_pred` (1e-9).
6. Métricas recalculadas: `rel_l2` e `max_abs_error` contra a solução analítica; `residual_rms = sqrt(mean((d4 - 1)^2))` e `residual_max` em `eval.xi`; contornos com sinal iguais ao replay em 0 e 1.
7. Derivadas honestas: `d2` e `d4` conferem com diferenças finitas independentes de `w` (tolerância que escala com `1 + max|d4 - 1|`), e `d2` nos apoios confere com os estênceis unilaterais da #13.
8. `pinn_hard_bc`: os quatro contornos com módulo < 1e-9.
9. Gate didático: `gate_passed == (rel_l2 <= 0.01)`, com `rel_l2` recalculado.
10. Casos dimensionais: todo caso válido da fixture para toda corrida; com carga não nula, `rel_l2_m` confere com o oráculo SI em `evaluation_x_m`; carga nula é `NOT_APPLICABLE_ZERO_LOAD`.
11. `validate_report` aceita o relatório versionado, inclusive copiado para outro diretório, e acusa 13 adulterações (predição, métrica, gate, hash da fixture, malha de avaliação, resíduo, contorno, variante removida, limiar, vazamento treino/avaliação, peso, caso dimensional, versão do schema), números não finitos, JSON malformado e arquivo ausente.
12. Com torch: treino curto determinístico por seed, sementes diferentes dão modelos diferentes, o baseline supervisionado não treina em pontos de avaliação e 200 passos reduzem o resíduo em relação a 5.
13. Não se aplica a MDF nem derivados de madeira; não é certificação estrutural.
