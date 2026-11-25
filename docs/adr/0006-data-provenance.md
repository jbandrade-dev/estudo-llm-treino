# ADR-0006 — Proveniência, splits e privacidade
Status: ACEITO — decisão de jbandrade-dev em 2026-11-25. Contexto: corpus externo com licenças variadas; vazamento invalida avaliação. Decisão: manifesto por fonte e versão, direitos verificados, dedup antes de split por grupo/documento, holdout protegido, datasets/pesos privados fora do Git. Alternativa: baixar corpus inteiro e split aleatório por janela; rejeitada. Consequência: auditoria extra e rastreabilidade. Critério de VALIDADO: reprodução de hashes, ausência de interseção conhecida e auditoria de exemplos. Dados de clientes só com autorização e desidentificação.


Validação posterior: #5. Status ACEITO exige registro explícito de decisão do proprietário humano; não depende da execução destas issues. VALIDADO exige evidências e revisão independente.
