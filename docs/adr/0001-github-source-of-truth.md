# ADR-0001 — GitHub como fonte de verdade
Status: ACEITO — decisão de jbandrade-dev em 2026-11-25. Contexto: LLMs heterogêneos não compartilham contexto ou estado confiável. Decisão: issues com dependências, ADRs versionados, PRs com evidência, worktree por issue, coordenador serializa claim; snapshot derivado. Alternativas: planilha, estado duplicado manual, orquestrador central obrigatório. Rejeitadas por divergência/complexidade. Consequência: fluxo manual imediatamente viável; automação precisa respeitar lock e revisão. Critério de VALIDADO: dois agentes executam fatias independentes sem conflito e outro reproduz resultado. Reavaliar se volume exigir fila transacional.


Validação posterior: #7 e #22. Status ACEITO exige registro explícito de decisão do proprietário humano; não depende da execução destas issues. VALIDADO exige evidências e revisão independente.
