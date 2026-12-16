# harness/eval/statistical — gate estatístico E02 (issue #25), provisório

Somente stdlib (Python 3), CPU, sem rede. Implementa a extensão estatística do
[ADR-0003](../../../docs/adr/0003-scientific-gates.md): limite inferior unilateral exato de 95% (Clopper–Pearson)
sobre o relatório do avaliador #6 (`engmath_eval_report/0.1-provisional`). Não altera o avaliador, o contrato de
dados, o treino (#10) nem decide aprovação humana. Contrato novo sem ADR próprio (`engmath_stat_gate/0.1-provisional`).

## Módulos

| módulo | o que faz |
|---|---|
| `clopper_pearson.py` | `lower_bound` (float, bisseção na cauda binomial em log), `meets_target` (decisão em racional exato: L >= alvo sse P(X >= k \| alvo) <= alfa; igualdade passa), `failure_upper_bound`, `max_failures`, `min_n_zero_failures`. Alvo e alfa como `str`/`Fraction`; `float` é recusado. |
| `gate.py` | `evaluate(report, decision=..., role=..., planned=...)` aplica o gate às quatro métricas agregadas e gera diagnósticos; `table()` dá falhas máximas e n mínimo por alvo. |
| `cli.py` | `python -m harness.eval.statistical evaluate|table`. |

## Gate (proposta do ADR-0003)

| métrica | acertos | denominador | alvo | n mínimo sem falhas | falhas máximas no test completo |
|---|---|---|---|---|---|
| JSON | `valid_json` | todos (1200) | 99,5% | 598 | 1 de 1200 |
| ação | `action_correct` | todos (1200) | 99% | 299 | 6 de 1200 |
| args exatos | `args_exact` | calculate elegíveis (951) | 98% | 149 | 11 de 951 |
| equivalência funcional | `functional_equivalent` | calculate elegíveis (951) | 98% | 149 | 11 de 951 |

Predição ausente já conta como falha no avaliador #6 (o denominador é o gold inteiro). Por métrica: denominador
menor que o n mínimo, ou diferente do test completo planejado (1200 / 951 na seed atual), dá `INCONCLUSIVO`; senão
`PASS` ou `FAIL` pelo limite inferior. Gate: `FAIL` se alguma métrica falha, senão `INCONCLUSIVO` se alguma é
inconclusiva, senão `PASS`. Relatório do avaliador com status diferente de `OK` (predição duplicada ou id
desconhecido) dá `INVALIDATED`.

Diagnóstico, nunca gate: acerto de ação por classe, exatidão de clarificação/rejeição, limite superior da taxa de
execução insegura (zero observadas não prova risco zero) e qualquer avaliação com `--role stress` ou `--role smoke`.

## Decisão do dono

`--decision ACEITA|REJEITADA|PENDENTE` é obrigatório e não tem default: o código não lê o ADR nem se ativa pelo merge.
Só com `ACEITA` e `--role test` o resultado bloqueia promoção (`blocks_promotion`); `PASS` nunca é GO por si só,
porque os critérios originais, stress e E2E continuam valendo. Com `PENDENTE`/`REJEITADA` é só diagnóstico. O
ADR-0003 registra hoje "Extensão estatística: ACEITA — decisão de jbandrade-dev em 2026-11-25"; quem roda o gate
copia essa decisão para a flag e a registra no relatório.

## Comandos (CPU, na raiz do repositório)

```
python -m harness.eval score MANIFEST.json test PRED.jsonl --out eval_report.json
python -m harness.eval.statistical evaluate eval_report.json --decision ACEITA [--out gate.json]
python -m harness.eval.statistical table
PYTHONPATH=. python -m unittest discover -s tests/science/statistical -t tests/science/statistical
```

Exit 0 = gate `PASS` ou resultado só diagnóstico; 1 = gate ativo e não `PASS`, ou relatório inválido; 2 = uso.

## Testes e referência independente

`tests/science/statistical/_reference.py` recalcula tudo por outra rota (cauda pelo lado dos acertos com
`math.comb` e `Fraction`, bisseção diádica exata, sem log). Os testes comparam limites e decisões com ela, conferem
as formas fechadas (k = n: alfa^(1/n); k = 0: 0), as fronteiras 1/6/11 falhas, 100/100 insuficiente para 99%,
600/600 suficiente para 99,5%, classes ask (117) e reject (132) abaixo de 99% mesmo sem erro, e o fluxo scorer → gate
com 1200 casos sintéticos do gerador (fora de `data/` e do holdout real).

## Limitações

- `lower_bound` é float (erro ~1e-12); decisões de gate não dependem dele.
- 951 calculate elegíveis vale para a seed atual; outra seed ou holdout exige `--planned-calculate` explícito e
  registro da mudança (nova versão de hipótese/holdout, ADR-0003).
- O gate não avalia stress nem E2E: são critérios originais de outras etapas.
