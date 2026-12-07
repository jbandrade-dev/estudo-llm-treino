# E02 — gate estatístico da extensão do ADR-0003 (issue #25)

Estado: implementação e testes do cálculo. **Nenhum modelo foi avaliado** e nenhum holdout real foi lido: o gate
no test completo fica **NÃO AVALIADO** até existir predição do modelo da #10. Nada aqui ativa o gate.

- Base: `87a33b06e7e52478d64ff67ddbeba316b10afa77` (main, merge do #45).
- Código: [`harness/eval/statistical/`](../../harness/eval/statistical/README.md); testes:
  `tests/science/statistical/`. Somente stdlib, CPU, sem rede, sem GPU, sem gasto.
- Método: Clopper–Pearson unilateral exato, alfa = 1/20 (95%). Decisão de gate em racional exato
  (P(X >= k | alvo) <= alfa); limites reportados em float.

## Decisão da extensão

O ADR-0003 registra: "Extensão estatística: ACEITA — decisão de jbandrade-dev em 2026-11-25". O código não lê essa
linha: quem roda o gate passa `--decision ACEITA|REJEITADA|PENDENTE` e a decisão sai no JSON do resultado. Com
ACEITA, o gate bloqueia só a promoção de #10 (não início nem treino). Com PENDENTE ou REJEITADA, o resultado é
diagnóstico. A confirmação de que a ativação vale a partir deste merge é do dono, na revisão deste PR.

## Denominadores e limites (`table.json`)

Falhas máximas f com que (n − f)/n ainda tem limite inferior >= alvo; entre parênteses o limite inferior nesse f.
"—" = nem zero falhas atinge o alvo (resultado INCONCLUSIVO por denominador insuficiente).

| alvo | n mínimo sem falhas | n=100 | n=600 | n=951 | n=1200 |
|---|---|---|---|---|---|
| 99,5% (JSON) | 598 | — (97,05% com 0 falhas) | 0 (99,502%) | 1 (99,502%) | **1** (99,605%) |
| 99% (ação) | 299 | — | 1 (99,212%) | 4 (99,040%) | **6** (99,016%) |
| 98% (args, equivalência) | 149 | — | 6 (98,036%) | **11** (98,093%) | 15 (98,082%) |

Em negrito os denominadores do gate: JSON e ação sobre os 1200 casos do test completo; args exatos e equivalência
funcional sobre os 951 calculate elegíveis (seed atual). Os números batem com a referência preparatória da issue
(comentário de 29/11, base d5000af: 1/1200, 6/1200, 11/951; 100 insuficiente para 99%; 600/600 atinge 99,5%).

Diagnóstico, não gate (ADR-0003): limite inferior de ação por classe com zero erros fica em 97,47% para ask (n=117)
e 97,76% para reject (n=132), abaixo de 99% por construção. Limite superior da taxa de falha com zero falhas em
n=1200: 0,249% (zero falhas não prova risco zero). Stress (n=300) e smoke (n=100) só como diagnóstico.

## Regras de resultado

| situação | métrica | gate |
|---|---|---|
| n < n mínimo sem falhas | INCONCLUSIVO | — |
| n diferente do planejado (1200 / 951) | INCONCLUSIVO | — |
| limite inferior >= alvo | PASS | PASS só se as 4 passam |
| limite inferior < alvo | FAIL | FAIL se qualquer uma falha |
| relatório do avaliador não OK (duplicata, id desconhecido) | — | INVALIDATED |
| `--role stress` ou `smoke` | calculado | INCONCLUSIVO, nunca bloqueia |

Gate PASS não é GO: critérios originais, stress e E2E continuam.

## Evidência

```
git rev-parse HEAD                                    # 87a33b06e7e52478d64ff67ddbeba316b10afa77 (base)
python3.11 -m harness.eval.statistical table --out reports/E02/table.json
PYTHONPATH=. python3.11 -m unittest discover -s tests/science/statistical -t tests/science/statistical
python3.11 tests/ci/ci_runner.py --mode all --report /tmp/r.json
python3.11 scripts/kaggle_ops.py selftest
```

SHA-256 de `table.json`: `16eaa089e34aee8ad0ec4a6b449a1f718a447b31e3186fe5d4346a6959633681`.

Testes: 51 em `tests/science/statistical/`, incluindo comparação com uma referência independente
(`_reference.py`: cauda pelo lado dos acertos, `math.comb` + `Fraction`, bisseção diádica exata) e o fluxo
scorer #6 → gate com 1200 casos sintéticos do gerador (fora de `data/` e do holdout). Mutação local: 36 mutantes de
fonte; 5 sobreviveram na primeira rodada, 4 viraram testes novos (n = n mínimo − 1, `denominators.all` maior que
`counts.total`, contagem booleana, igualdade em `min_n_zero_failures`) e 1 é equivalente (`max_failures` nunca
chega a f = n, porque k = 0 nunca atinge alvo > 0).

## Limitações

- 951 depende da seed atual do gerador; outro holdout exige `--planned-calculate` explícito e nova versão de
  hipótese/holdout (ADR-0003).
- Não há resultado de modelo: a decisão PASS/FAIL/INCONCLUSIVO real sai quando #10 gerar predições no test completo.
- `lower_bound` em float tem erro ~1e-12; nenhuma decisão de gate depende dele.
