# ADR index
Status inicial: PROPOSTO. Somente o proprietário humano registra ACEITO (decisão de arquitetura, não comprovação) após revisão independente; VALIDADO exige evidências e revisão das issues de validação indicadas abaixo. Merge por si só não valida nem aceita ADR automaticamente. Decisões de orçamento/produção exigem autorização separada. Mudança posterior via ADR superseding, sem apagar histórico.
- [0001 GitHub como fonte de verdade](0001-github-source-of-truth.md)
- [0002 cálculo determinístico e limites](0002-deterministic-engine.md)
- [0003 avaliação independente e gates](0003-scientific-gates.md)
- [0004 CPU-first e orçamento](0004-compute.md)
- [0005 isolamento e integração gradual](0005-isolation.md)
- [0006 rastreabilidade dos dados](0006-data-provenance.md)
- [0007 política dimensional PANEL_MDF_V2](0007-panel-mdf-v2.md) (PROPOSTO)

## Validação por issue
0001: #7 e #22; 0002: #9, #21; 0003: #6 e #25 (validação da extensão estatística, se aprovada); 0004: #8; 0005: #4, #21; 0006: #5. Os critérios de aceite nos ADRs são critérios de VALIDADO, nunca pré-requisitos para ACEITO. Registrar evidências e autor da decisão em atualização versionada; não antecipar status.
