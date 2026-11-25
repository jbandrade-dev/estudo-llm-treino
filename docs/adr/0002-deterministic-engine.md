# ADR-0002 — Cálculo determinístico e segurança
Status: ACEITO — decisão de jbandrade-dev em 2026-11-25 (preserva contrato existente). Contexto: erro de medida pode causar dano material. Decisão: LLM extrai e roteia; Decimal/solver validado calcula; confirmação humana de cotas; MLP/PINN só pesquisa até revisão. Alternativa: cálculo direto pelo LLM/rede aproximadora; rejeitada para dimensões exatas. Consequência: mais interfaces, precisão auditável. Critério de VALIDADO: testes de unidades, allowlist, recusa e zero execução inválida aceita; fabricação requer aprovação profissional.


Validação posterior: #9 e #21. Status ACEITO exige registro explícito de decisão do proprietário humano; não depende da execução destas issues. VALIDADO exige evidências e revisão independente.
