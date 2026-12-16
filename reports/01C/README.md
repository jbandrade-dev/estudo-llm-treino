# 01C (#23) — PANEL_MDF_V2: relatório do executor

Status do executor: pronto para revisão independente (não é PASS). ADR-0007 ACEITO por jbandrade-dev em 2026-12-16 (0,5 mm e sobras à esquerda).

- Base: `798924f13b09f976e51ab01ffecf5d51fbc54ecf` (main após PR #48). Branch: `claude/project-thread-u7hc4k`. CLAIM `4e2ec1b5a6a5`.
- Política: `engmath/policies/panel_mdf_v2.py`; decisão em `docs/adr/0007-panel-mdf-v2.md`. `engmath/engine.py` (V1) não foi alterado.
- Caso âncora: 1000 mm, MDF 18, 2 divisórias. V1 dá vão 309,333… mm; V2 dá `[309.5, 309.5, 309]` (soma 928), prateleiras 4×305,5 e 2×305; 3 portas com folga 3 mm dão `[329.5, 329.5, 329]`.

## Comandos (CPU, Python 3.11.x, sem rede, sem GPU)
```
python3.11 -m unittest tests/policies/test_panel_mdf_v2.py
python3.11 tests/ci/ci_runner.py --mode all --report /tmp/ci.json --markdown-summary /tmp/ci.md
python3.11 scripts/kaggle_ops.py selftest
```
Testes de aceitação: `tests/policies/test_acceptance_01c_policy_v2.py`, escritos por outra sessão a partir do contrato e trazidos sem edição de `claude/project-thread-0i3s5h@3216013` (sha256 `a4b0a0a7e823d1de314dc60c1571e83c5c8097a749b69751c5c87f6b191e32d4`). Na base 798924f: 17 vermelhos, 2 verdes (guardas da V1).

Resultados locais: 30 testes OK (19 de aceitação + 11 do executor); ci_runner todos PASS (slice `tests/policies` incluído); selftest OK.

## Oráculo independente
Os testes usam `fractions.Fraction` e a fórmula fechada `ceil((U - i)/n)` unidades de 0,5 mm para a parte i, sem chamar os helpers do módulo. Conferido para U de 1 a 1199 e n de 1 a 5, e numa grade de 864 especificações (largura, espessura, divisórias, portas, folga, montagem) com soma exata, grade de 0,5 mm, desvio ≤0,5 mm em relação à V1 e contagem de peças igual à V1.

## Mutação
13 mutantes manuais no módulo (troca de lado das sobras, resolução, remoção da checagem de grade, limites, folga, quantidades, agrupamento, aviso). Todos os 13 são mortos pela suíte completa (executor + aceitação). Na primeira rodada, só com a suíte do executor, o mutante "agrupar só por comprimento" sobrevivia e foi chamado de equivalente por engano: nas portas o comprimento é constante e a largura varia, então ele junta 2×329,5 + 1×329 numa linha de 3×329,5 e muda custos. A revisão independente R1 apontou; o teste âncora agora confere as linhas de porta e mata esse mutante.

## Limitações
- Resolução 0,5 mm, tolerância ±0,5 mm e sobras à esquerda são propostas do executor; precisam de revisão de especialista e decisão do proprietário.
- Não trata kerf, fita de borda na cota de corte, nesting nem ferragens (iguais à V1).
- Nenhuma saída autoriza fabricação. Sem gasto, GPU, publicação ou integração com #21.
- O índice `docs/adr/README.md` ganhou uma linha para o ADR-0007 (fora dos paths do CLAIM, exigida pelos testes de aceitação).
