# Architecture
## Planos
Control plane: GitHub issues, ADRs, PRs, CI, registro de runs; harness leve (CLI + adaptadores opcionais AIOS). Data plane: geradores/curadoria -> manifestos e splits -> preflight -> treino CPU/CUDA/Kaggle -> checkpoints -> avaliador independente -> relatórios -> registro de candidatos.
Serving: BFF -> extrator LLM -> schema e confirmação -> dispatcher allowlist -> Decimal ou solver validado -> auditoria. MLP/PINN apenas pesquisa até revisão técnica; não delegar medidas exatas a aproximações.
## Interfaces propostas
ExperimentSpec: id, hypothesis, dataset_revision, model_revision, config_hash, baseline, budget, gates. RunManifest: run_id, issue, commit, environment, seed, dataset hashes, config, hardware, observed steps/tokens, metrics path/hash, artifact hashes, status. Review: run_id, reviewer, evidence, verdict, limitations. JSON Schema versionado e testes negativos a implementar; não declarar API pronta.
## Diretórios
Manter engmath/, scripts/, notebooks/ atuais. experiments/02-mlp, 03-pinn, 04-optimization, 05-hybrid, 06-transformer isolados; harness/ contratos e adapters; reports/ runs pequenos; .github/ templates e CI. Dependências por ambiente, locks; CPU primeiro. Pesos/datasets fora do Git. Sem serviço central adicional antes do piloto; MLflow/DVC opcionais após ADR.
## Falhas
Jobs com idempotência, lease de recurso, timeout, retry limitado; checkpoint antes de perda de sessão; validar hash no download; falha de gate bloqueia candidato e registra motivo. Não alterar estado científico pelo simples término do job.
