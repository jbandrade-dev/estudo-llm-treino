# ADR-0003 — Avaliação independente
Status: PROPOSTO. Contexto: lições BEE e Manacá mostram que loss e benchmark compartilhado podem ocultar defeito. Decisão: holdout selado, referência independente, teste de mutação, baseline pareado, relatório de negativos e invalidation. Alternativa: aceitar loss/benchmark do trainer; rejeitada. Consequência: mais testes antes de GPU e revisor independente. Critério de VALIDADO: falhas intencionais detectadas; IC e denominadores; evidências preservadas. Mudança de hipótese/holdout exige nova versão.


Validação posterior: #6 e #25. Status ACEITO exige registro explícito de decisão do proprietário humano; não depende da execução destas issues. VALIDADO exige evidências e revisão independente.
