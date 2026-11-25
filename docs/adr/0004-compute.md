# ADR-0004 — CPU-first, GPU com quota e checkpoint
Status: ACEITO — decisão de jbandrade-dev em 2026-11-25. Contexto: VRAM local declarada 6GB e Kaggle T4, sessões interrompíveis. Decisão: micro-overfit CPU, smoke FP16 GPU0, preflight, orçamento explícito, resume completo; medir multi-GPU antes de usar. 06 começa 5–30M. Alternativa: reproduzir Manacá em escala original; rejeitada por orçamento/hardware. Consequência: resultados exploratórios e escala gradual; sem custo pago sem autorização. Critério de VALIDADO: teste resume e limite/abort.


Validação posterior: #8. Status ACEITO exige registro explícito de decisão do proprietário humano; não depende da execução destas issues. VALIDADO exige evidências e revisão independente.
