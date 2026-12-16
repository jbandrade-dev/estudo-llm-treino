# Contrato de aceitação 01C (issue #23): política dimensional PANEL_MDF_V2

> Contrato de aceitação escrito por sessão independente do executor, antes da implementação (base `798924f`). Os testes ao lado são a forma executável deste contrato e não devem ser editados pelo executor: mudança de contrato se pede à sessão de testes ou ao proprietário. Passar nos testes não aprova modelo, não autoriza fabricação nem merge.

Teste: `tests/policies/test_acceptance_01c_policy_v2.py` (19 testes, stdlib, CPU).

## Entradas e saídas
- Módulo `engmath/policies/panel_mdf_v2.py` (stdlib e `Decimal`, sem numpy nem torch). `engmath/engine.py` (V1) não muda.
- Constantes: `POLICY_VERSION == "PANEL_MDF_V2"`; `RESOLUTION_MM` e `TOLERANCE_MM` do tipo `Decimal`, com `0 < RESOLUTION_MM <= 1`, `1 / RESOLUTION_MM` inteiro e `RESOLUTION_MM <= TOLERANCE_MM <= 1`. O valor da resolução é decisão do ADR; os testes são paramétricos nele.
- `split_even(total, n) -> list[Decimal]`: `total` Decimal ou int, `n` inteiro >= 1.
- `calculate_cabinet_v2(spec) -> dict`: formato da V1 com `policy == "PANEL_MDF_V2"`, chaves no topo `resolution_mm` e `tolerance_mm` (strings), `dimensions.bays_mm` e `dimensions.door_widths_mm` (listas de strings; vazia se não há portas).
- Erros: sempre `engmath.engine.ValidationError`.

## Invariantes (conferidas com oráculo próprio em `fractions.Fraction`)
1. Conservação exata: `sum(split_even(total, n)) == total`; soma dos vãos + `(dividers + 2) * panel_mm == width_mm`; soma das portas + `gap_mm * (doors + 1) == width_mm`.
2. Grade: todo item é múltiplo de `RESOLUTION_MM`; toda medida em `dimensions` e em `pieces` é string na grade (nenhuma dízima).
3. Distribuição de sobras: com `k` passos de sobra, exatamente `k` itens recebem um passo a mais; ordem não crescente (sobras nos primeiros itens); `max - min <= RESOLUTION_MM`; desvio de cada item em relação ao valor exato menor que um passo e `<= TOLERANCE_MM`.
4. Caso âncora 1000 mm, painel 18, 2 divisórias: vãos somam 928 e não são todos iguais.
5. Rejeição: total fora da grade, total <= 0, `n < 1`, `n` bool ou não inteiro, NaN, infinito; medida de entrada fora da grade; tudo o que a V1 rejeita.
6. Prateleiras: por vão, largura = vão - 4 e profundidade = `depth_mm - 20`; soma de `qty` = `(dividers + 1) * shelves_per_bay`. Portas: larguras = `door_widths_mm`, altura = `height_mm - 2 * gap_mm`.
7. Onde a V1 é exata (vão e porta na grade), V2 coincide com a V1 em `pieces`, `totals` e nas chaves comuns de `dimensions`.
8. Determinística; não muta a entrada; saída serializável em JSON.
9. `scope_warnings` contém todos os avisos da V1 e pelo menos um a mais com "fabrica" (não autoriza fabricação).
10. V1 congelada: hash do comportamento de `calculate_cabinet` sobre 400 specs semeadas está fixado no teste.
11. Governança: exatamente um `docs/adr/*.md` menciona `PANEL_MDF_V2`, com `Status: PROPOSTO|ACEITO|VALIDADO`, cita o valor da resolução e está linkado em `docs/adr/README.md`. ACEITO é decisão do proprietário.
