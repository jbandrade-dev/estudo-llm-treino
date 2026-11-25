# REDD — Research & Engineering Design Document v0.1
Status: proposta de arquitetura para revisão no PR #1. Dono humano jbandrade-dev decide objetivos, orçamento, produção, aceitação de ADRs e merge de H00; coordenador inicial até delegação expressa. Este documento é índice normativo; as especificações vinculadas governam seus domínios. O EngMath-01 existente continua no lugar.

## Objetivo
Construir e aprender modelos pequenos e sistemas híbridos de engenharia, inicialmente moveleira, com execução local/Android/VPS e pesquisa reproduzível. Dois resultados independentes: (A) extrator técnico útil com motor exato; (B) laboratório capaz de treinar redes próprias. Resultado negativo válido é entrega de pesquisa, não aprovação de modelo. Não automatizar fabricação nem extrapolar política construtiva.

## Leitura obrigatória
- [PRD](PRD.md), [Research Spec](RESEARCH_SPEC.md), [Harness](HARNESS_SPEC.md)
- [Architecture](ARCHITECTURE.md), [Roadmap](ENGMATH_RESEARCH_ROADMAP.md), [Data](DATASET_SPEC.md)
- [Training](TRAINING_PROTOCOL.md), [Evaluation](EVALUATION_PROTOCOL.md), [Compute](COMPUTE_BUDGET.md), [Deployment](DEPLOYMENT_SPEC.md)
- [Referências](RESEARCH_REFERENCES.md), [análise de upstreams](UPSTREAM_STUDY.md), [ADRs](adr/README.md), [backlog](BACKLOG.md).
- [Convenções canônicas](CONVENTIONS.md) e AGENTS.md orientam todas as fatias; instruções específicas do 01 somente #9/#10.

## Autoridade
Git: contratos, decisões, código e relatórios. Issues: execução e dependências. PR: revisão. GitHub Actions: evidências de CI, não decisão científica isolada. Artefatos pesados em armazenamento privado, com manifesto no Git. Runtime/MLflow é projeção operacional; não substituir Git. Divergência bloqueia gate. Não duplicar backlog em JSON editável manualmente.
