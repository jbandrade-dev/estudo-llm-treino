# ADR-0005 — Isolar experimentos e integrar por contrato
Status: ACEITO — decisão de jbandrade-dev em 2026-11-25. Contexto: 01 já tem código e contrato. Decisão: manter caminhos e dependências, novos experimentos isolados; integração somente após gates; CLI/harness leve antes de serviços adicionais. Alternativas: monólito e MLflow/DVC obrigatórios desde início. Consequência: paralelismo e menor blast radius, algum código de adapter. Critério de VALIDADO: regressões 01 passam; alterações de contrato versionadas. Avaliar MLflow/DVC e AIOS após piloto.


Validação posterior: #4 e #21. Status ACEITO exige registro explícito de decisão do proprietário humano; não depende da execução destas issues. VALIDADO exige evidências e revisão independente.
