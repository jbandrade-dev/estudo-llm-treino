# Convenções canônicas
- Experimentos: 01 mantém caminhos existentes; experiments/02-mlp, 03-pinn, 04-optimization, 05-hybrid, 06-transformer. Não criar aliases.
- C0–C6 exclusivamente checkpoints 01, definidos na missão específica docs/ENGMATH_01_AGENT_RULES.md. Protocolo transversal usa P0–P6.
- issue_state: BACKLOG, READY, CLAIMED, RUNNING, REVIEW, DONE, BLOCKED. Derivado do GitHub; DONE exige conclusão revisada.
- run_state: PLANNED, RUNNING, COMPLETED, FAILED, BLOCKED, INVALIDATED. COMPLETED descreve execução, não aprovação.
- review_verdict: PASS, NEEDS_CHANGES, BLOCKED, INVALIDATED, INCONCLUSIVO; resultado negativo válido pode PASS da pesquisa e NO-GO do modelo.
- adr_state: PROPOSTO, ACEITO, VALIDADO, SUPERADO, REJEITADO. ACEITO é decisão humana; VALIDADO é evidência posterior.
- promotion: GO, NO-GO, INCONCLUSIVO; não confundir com revisão de issue.
- #11/#13/#15 podem construir código e fixtures locais após #2 usando formato provisório próprio, explicitamente marcado, sem prometer compatibilidade; manifests interoperáveis e integração apenas após #3/#5; suas issues sucessoras dependem dos contratos aplicáveis. 
- #24 mede GGUF do Qwen separadamente de 06; #22 consolida relatório final. Todos os links das issues devem apontar para commit fixo ou main pós-merge.

- Paths exclusivos: #25 harness/eval/statistical/ e tests/science/statistical/ (excluídos de #6); #23 engmath/policies/ e tests/policies/ (V2, não alterar V1); #24 infrastructure/benchmark/qwen/ e reports/01D/.
- #25 é diagnóstico até decisão explícita no ADR-0003; se aprovada, bloqueia só promoção de #10, não início/treino. Dependência de início de #10: #9. #21 depende de #23, que não depende de #11.
- #23 e #24 seguem regras gerais e suas issues, não missão completa #9/#10; #24 consulta C5 apenas como referência de GGUF, sem iniciar treino ou exportação fora de escopo.
