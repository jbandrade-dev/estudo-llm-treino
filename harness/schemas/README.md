# harness/schemas — contratos H01 (issue #3), provisórios

JSON Schemas versionados (draft 2020-12) de `ExperimentSpec`, `RunManifest` e `Review`, mais a CLI
`validate-run`. Base: `ca6c960`. Somente stdlib (Python 3), CPU, sem rede. Contrato novo, sem ADR próprio:
a interface proposta está em `docs/ARCHITECTURE.md`; alterar campos exige nova versão (`.v2.`) e, se afetar
outro agente, ADR.

| Schema | Arquivo | `schema_version` |
|---|---|---|
| ExperimentSpec | `experiment_spec.v1.schema.json` | `experiment_spec/1` |
| RunManifest | `run_manifest.v1.schema.json` | `run_manifest/1` |
| Review | `review.v1.schema.json` | `review/1` |

## Comando (CPU)

Na raiz do repositório:

```
python -m harness.schemas validate-run CAMINHO.json [--kind run_manifest|experiment_spec|review] [--format text|json]
```

O tipo é deduzido de `schema_version` (padrão `run_manifest`).

| Resultado | Exit | Significado |
|---|---|---|
| `OK` | 0 | estrutura e regras cruzadas válidas |
| `FAIL` | 1 | violação; lista códigos `E_*` |
| (uso) | 2 | argumentos inválidos (argparse) |
| `PENDENTE` | 3 | válido, mas `run_state` é `PLANNED`/`RUNNING`: evidência de conclusão ainda não existe |

`OK/PENDENTE/FAIL` é o resultado da *validação do documento*. Não é `run_state`, `review_verdict`,
`promotion` nem `issue_state` (CONVENTIONS.md); `OK` não aprova modelo, e `COMPLETED` descreve execução, não mérito.

## Campos obrigatórios do RunManifest (v1)

Sempre: `schema_version, run_id, issue, commit, run_state, seed, environment, hardware, dataset
(revision, manifest_sha256, files[path, role, sha256], holdout_used_for_training=false), config
(path, sha256), authorization (source, gpu_authorized, max_steps/tokens/seconds/retries/cost),
metrics_planned (>=1)`. Com `COMPLETED`: também `observed, metrics (path, sha256, names), artifacts`, e todas as
`metrics_planned` devem constar em `metrics.names`. `FAILED/BLOCKED/INVALIDATED` exigem `reason`.
`hardware.device=cuda` exige `authorization.gpu_authorized=true`. `observed` não pode exceder os limites
autorizados. `phase` é P0–P6; `legacy_checkpoint` (C0–C6) só com `experiment` `01`. Chaves `x-*` são extensões livres.

## Catálogo de erros (`engmath-validation-errors/1`)

Códigos estáveis em `validate.ERROR_CODES`. Principais: `E_MISSING_HASH`, `E_MISSING_DATASET`,
`E_MISSING_AUTHORIZATION`, `E_MISSING_METRIC`, `E_INVALID_HASH`, `E_VALUE_NOT_ALLOWED`, `E_HOLDOUT_TRAINING`,
`E_GPU_NOT_AUTHORIZED`, `E_BUDGET_EXCEEDED`, `E_REVIEWER_NOT_INDEPENDENT`, `E_UNSUPPORTED_SCHEMA_VERSION`.
Mudar o significado de um código exige nova versão do catálogo.

## Testes

```
python -m unittest discover -s harness/tests -v
python -m pytest harness/tests        # opcional, se pytest estiver instalado
```

Fixtures em `harness/tests/fixtures/` são sintéticas e provisórias. Não há dependência de `jsonschema`:
`minischema.py` implementa o subconjunto usado e levanta erro para palavra-chave desconhecida. Os `.schema.json`
seguem JSON Schema padrão, mas a equivalência com um validador externo não foi verificada.
