# 04B: heurísticas e solver exato de nesting (issue #16)

> Formato local provisório (`0.2.0-provisional`, PROVISIONAL_LOCAL_ONLY), herdado da #15.
> Passar no validador é uma verificação geométrica de retângulos; **não autoriza fabricação**, CNC ou serra.

## O que tem aqui

`nesting_solvers/` (stdlib apenas, CPU):

| método | o que faz | garantia |
|---|---|---|
| `first_fit` | FFDH em prateleiras (shelf), peça "deitada" quando rotação e veio permitem; 2 estágios de guilhotina por construção | nenhuma de otimalidade; nunca declara INFEASIBLE |
| `guillotine` | retângulos livres estilo Jylänki (best short side fit), split com banda de kerf, 4 ordenações × 4 regras de split, fica com o melhor layout válido | idem |
| `exact` | branch and bound completo em posições de padrão normal (somas de `dim + kerf` a partir da borda útil), objetivo lexicográfico (nº de chapas, área bruta das chapas), incumbente = melhor heurística | OPTIMAL e INFEASIBLE são provas, desde que não haja timeout |

API: `solve(problem: ProblemSpec, method, *, time_limit_s=5.0, seed=0) -> SolveResult`.
`SolveResult` traz `status` (`OPTIMAL`/`FEASIBLE`/`INFEASIBLE`/`UNKNOWN`), `solution` (`SolutionSpec` em mm ou `None`), `report` (o `ValidationReport` da #15), `sheets_used`, `lower_bound_sheets`, `gap`, `gross_waste_mm2`, `elapsed_s`, `timed_out`, `fallback_used`, `infeasibility_proof`, `problem_violations`, `stats`.

### Invariantes

1. Nenhuma solução é devolvida sem `validate_solution` (#15) dar `is_valid=True`. Candidatos que falham (por exemplo, limite de estágios) são descartados e contados em `stats`.
2. `INFEASIBLE` só sai do `exact`, e só com prova: condições necessárias da #15 falhando (`necessary_conditions`) ou busca exaustiva concluída sem timeout (`exhaustive_search`). Heurísticas que não acham layout devolvem `UNKNOWN`.
3. Área nunca prova viabilidade. `lower_bound_sheets` é um bound de área (necessário). Uma heurística só diz `OPTIMAL` quando usa exatamente o LB de área e há um único tipo de chapa (aí o objetivo lexicográfico também é o mínimo).
4. Timeout: o `exact` devolve a melhor solução válida encontrada; se for a da heurística, `fallback_used=True`. Instâncias com mais de `EXACT_MAX_ITEMS=12` peças vão direto para o fallback.
5. Problema inválido (`validate_problem_spec` com violações): `UNKNOWN`, sem solução, sem exceção.
6. Aritmética em contexto `Decimal` privado (120 dígitos, todos os sinais de arredondamento como trap), conforme item 5 da migração CCP-0001; o contexto ambiente não é tocado.

### Por que o exato é completo

Num layout válido, empurrar cada peça para a esquerda e depois para baixo até encostar na borda útil ou ficar a exatamente um kerf de outra peça mantém o layout válido (a regra de kerf da #15 é `max(gap_x, gap_y) >= kerf`). Depois disso, toda coordenada x é `usable_x0 + Σ(w_j + kerf)` sobre um subconjunto de outras peças (idem y): os padrões normais de Herz/Christofides–Whitlock deslocados pelo kerf. Para layouts guilhotinados a compactação é feita dentro de cada sub-painel da árvore de cortes, então continua guilhotinado e com no máximo os mesmos estágios. Logo, enumerar só padrões normais não perde nenhuma solução viável nem ótima.

Podas: objetivo contra o incumbente; área restante vs área livre das chapas abertas mais as maiores chapas que ainda podem ser abertas; cópias idênticas em ordem crescente de (chapa, y, x); e, em chapas com guilhotina obrigatória, layout parcial que já não é separável (ou já excede `max_guillotine_stages`) é cortado. Essa última poda é correta porque "existe árvore de cortes com ≤ s estágios" é monótona ao remover peças. Ela usa uma reimplementação própria (`min_guillotine_stages`); os testes conferem que ela bate com o validador em todos os layouts aceitos e que ligar/desligar a poda não muda o resultado. A folha sempre passa pelo validador da #15.

O exato também é conferido contra uma busca exaustiva independente em grade (20 instâncias de uma chapa, viáveis e inviáveis): os veredictos batem.

### CP-SAT

A issue menciona "CP-SAT pequeno". O OR-Tools não está no `tests/ci/requirements.txt` com hashes, e mudar esse arquivo sai dos paths exclusivos da #16. Por isso o papel de solver exato pequeno ficou com o branch and bound acima, em Python puro, que roda no CI e dá provas de otimalidade e inviabilidade. Um backend CP-SAT (NoOverlap2D com intervalos alargados pelo kerf, guilhotina verificada a posteriori) fica como follow-up se o dono quiser a dependência.

## Comandos (raiz do repo)

```bash
# testes desta fatia
python -m unittest discover -s experiments/04-optimization/solvers/tests -t experiments/04-optimization/solvers/tests -v

# benchmark (mesmo orçamento por método e instância)
python experiments/04-optimization/solvers/benchmark.py --time-limit 2 --out experiments/04-optimization/reports/
```

O benchmark roda as 11 fixtures feasible/impossible da #15 e uma suíte sintética semeada (`nesting_solvers/instances.py`: tiny 10, small 10, medium 6, large 4). Cada solução é revalidada duas vezes (`validate_solution` e `validate_payload` sobre o dict cru) antes de entrar em `experiments/04-optimization/reports/04b_benchmark.json`; o `.md` ao lado é o resumo. Schema: `engmath.04b.benchmark/1`.

## Limitações conhecidas

- Exato só para instâncias pequenas (≤ 12 peças) e ainda pode estourar o tempo quando o LB de área é frouxo (provar que não cabe em 1 chapa quando a resposta é 2 exige varrer todos os layouts de 1 chapa). Nesses casos o status é `FEASIBLE` com `timed_out=True`.
- Soluções saem sem plano de cortes explícito (`cuts=None`); a guilhotina é verificada pelo check implícito da #15.
- Estágios contam separação de peças, não refilo final (mesma semântica da #15).
- Kerf uniforme por chapa, sem raio de ferramenta, sem defeitos de chapa (limites herdados da #15).
- Instâncias sintéticas, não pedidos reais. `seed` é registrado mas os métodos atuais são determinísticos.
- Aprendizado de máquina não foi usado: as heurísticas e o exato já cobrem o escopo e não há dado que justifique.
