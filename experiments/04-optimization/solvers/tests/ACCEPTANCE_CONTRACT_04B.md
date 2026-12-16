# Contrato de aceitação 04B (issue #16): heurísticas e solver de nesting

> Contrato de aceitação escrito por sessão independente do executor, antes da implementação (base `798924f`). Os testes ao lado são a forma executável deste contrato e não devem ser editados pelo executor: mudança de contrato se pede à sessão de testes ou ao proprietário. Passar nos testes não aprova modelo, não autoriza fabricação nem merge.

Teste: `experiments/04-optimization/solvers/tests/test_acceptance_04b.py` (17 testes, stdlib, CPU). O oráculo é o validador geométrico da #15 (contrato `0.2.0-provisional`); nenhum resultado do solver é aceito sem revalidação.

## Interface
- Pacote `experiments/04-optimization/solvers/nesting_solvers`: `METHODS` contém `first_fit`, `guillotine`, `exact`; `solve(problem: ProblemSpec, method, *, time_limit_s, seed) -> SolveResult`.
- `SolveResult`: `method`, `status` em `OPTIMAL | FEASIBLE | INFEASIBLE | UNKNOWN`, `solution: SolutionSpec | None`, `sheets_used`, `lower_bound_sheets`, `gap`, `gross_waste_mm2`, `elapsed_s`, `timed_out`, `fallback_used`, `to_dict()`.
- Método desconhecido levanta `ValueError` ou `KeyError`. O solver roda com stdlib (OR-Tools é opcional e não existe no CI).

## Gates
1. Zero violações nos aceitos: `solution` não nula implica `validate_solution` sem violações, `sheets_used` igual ao do validador, `status` aceito e `lower_bound_sheets` inteiro entre 1 e `sheets_used`. `solution` nula implica `INFEASIBLE` ou `UNKNOWN` e `sheets_used` nulo.
2. Fixtures viáveis (5): `exact` com 10 s devolve layout válido; se `OPTIMAL`, não usa mais chapas que a solução de referência nem que qualquer outro método, e não houve timeout. Heurísticas resolvem pelo menos 4 dos 10 pares fixture x método e nunca declaram `INFEASIBLE`.
3. Fixtures impossíveis (6): nenhum método devolve layout; `exact` devolve `INFEASIBLE` sem timeout; heurística só pode dizer `INFEASIBLE` quando as condições necessárias da #15 já falham.
4. Área não é viabilidade: nas 3 fixtures em que a área cabe e as condições necessárias passam, `exact` ainda prova `INFEASIBLE`.
5. Limite inferior nunca passa do número de chapas de uma solução válida da mesma instância.
6. Timeout e fallback factível: instância com 40 tipos de peça e `time_limit_s = 0.2` retorna em menos de 5 s com layout válido; `FEASIBLE` sem prova exige `timed_out` ou `fallback_used`. Todo método respeita o orçamento.
7. Problema inválido pela #15 dá `UNKNOWN` sem solução e sem exceção.
8. Determinístico por seed; `solve` não muta o problema.
9. Oito instâncias aleatórias semeadas e viáveis por construção (kerf, bordas, veio, rotação proibida, guilhotina com limite de estágios): tudo o que é aceito é válido e `exact` sempre devolve layout.
10. Benchmark `experiments/04-optimization/reports/04b_benchmark.json`: `schema_version == "engmath.04b.benchmark/1"`, `validator_contract_version` igual ao da #15, `time_limit_s` único, `methods`, `instances[]` com `instance_id`, `problem` cru e `results[method]` com `status, sheets_used, lower_bound_sheets, gap, gross_waste_mm2, elapsed_s, timed_out, fallback_used, solution`. Contém as 11 fixtures sem alteração e instâncias geradas; todos os métodos em todas as instâncias; `elapsed_s <= 1.5 * time_limit_s + 2`; cada layout é revalidado e chapas e desperdício conferem com o validador; `gap == 0` exatamente quando chapas igualam o limite inferior; `OPTIMAL` nunca é batido.
