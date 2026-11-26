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

## Regras de validação e contrato (revisão REV03)

- **Números finitos.** `load_json_strict` rejeita `NaN`, `±Infinity` e overflow (`1e999`, `-1e999`) com
  `E_INVALID_JSON`; `validate_document` rejeita floats não finitos em qualquer posição, inclusive extensões `x-*`
  (`E_NON_FINITE`). Limites e `threshold` sempre finitos (ADR-0004: orçamento explícito). Underflow (`1e-999` → `0.0`) é finito.
- **Contadores inteiros.** `steps/tokens/retries` e `max_steps/max_tokens/max_retries` são `integer >= 0`
  (como no draft, `3.0` conta como inteiro; booleano nunca). `seconds/cost` e seus limites podem ser fracionários.
- **Texto não vazio de verdade.** `$defs/text` exige ao menos um caractere que não seja espaço Unicode nem invisível comum
  (ZWSP/ZWNJ/ZWJ, word joiner, BOM). `source`, identidades, nomes de métricas, `hypothesis` etc. só com espaço não valem.
  Outros caracteres invisíveis ou confundíveis (homóglifos) não são cobertos. É checagem de **declaração**: `source` e
  identidade não são autenticadas nem verificadas.
- **Treino × holdout.** Além de `holdout_used_for_training=false`, é `E_HOLDOUT_TRAINING` quando um arquivo `holdout`
  tem o mesmo `sha256` ou o mesmo caminho normalizado (NFKC, `\`→`/`, `normpath`, casefold) de um arquivo `train`.
  Detecta só colisão *declarada e conhecida*; não prova ausência de vazamento (conteúdo, quase-duplicatas, derivados).
- **Independência do revisor.** Identidades comparadas com NFKC, espaços colapsados e casefold. Compara declarações.
- **Ausência em `observed`.** `retries`/`cost` ausentes significam *não informado* (desconhecido), não zero, e não provam
  que o orçamento foi respeitado. `COMPLETED` exige a lista `artifacts`, mas ela pode ser vazia: não se exige artefato de
  toda corrida sem decisão explícita (pendente de ADR/issue de avaliação).
- **Fora do escopo de H01.** Hash é só formato: não há verificação de existência ou conteúdo dos arquivos, de autorização real
  nem dos gates estatísticos (ADR-0003); isso pertence a camada posterior (#6/#25).

### Paridade com o draft 2020-12

`minischema.py` tem o mesmo resultado estrutural que `Draft202012Validator` para as palavras-chave usadas
(`integer` aceita `3.0`; `uniqueItems` usa igualdade JSON; `pattern` é busca sem âncora implícita). Divergências deliberadas:

1. `$` em `pattern` significa fim de texto (ECMA-262), então `"<hash>\n"` é rejeitado; o `jsonschema` em Python usa `re` e o aceitaria.
2. NaN/Infinity não são números válidos (o `jsonschema` em Python os aceita como `number`).
3. Regras procedurais além do schema (não expressáveis no draft): `E_BUDGET_EXCEEDED`, `E_NON_FINITE`, métricas planejadas ⊆
   reportadas, colisão treino×holdout, independência do revisor.

O schema inteiro é inspecionado antes de validar: palavra-chave não suportada em qualquer ramo levanta `SchemaError`.
`test_schemas.DraftParityTests` compara com `jsonschema` quando instalado (senão é ignorado, não é CI obrigatório).

## Catálogo de erros (`engmath-validation-errors/1`)

Códigos estáveis em `validate.ERROR_CODES`. Principais: `E_MISSING_HASH`, `E_MISSING_DATASET`,
`E_MISSING_AUTHORIZATION`, `E_MISSING_METRIC`, `E_INVALID_HASH`, `E_VALUE_NOT_ALLOWED`, `E_HOLDOUT_TRAINING`,
`E_GPU_NOT_AUTHORIZED`, `E_BUDGET_EXCEEDED`, `E_NON_FINITE`, `E_REVIEWER_NOT_INDEPENDENT`, `E_UNSUPPORTED_SCHEMA_VERSION`.
Mudar o significado de um código exige nova versão do catálogo; `E_NON_FINITE` é acréscimo.

## Testes

```
python -m unittest discover -s harness/tests -v
python -m pytest harness/tests        # opcional, se pytest estiver instalado
```

Fixtures em `harness/tests/fixtures/` são sintéticas e provisórias. Não há dependência de `jsonschema`:
`minischema.py` implementa o subconjunto usado e levanta erro para palavra-chave desconhecida. Os `.schema.json`
seguem JSON Schema padrão; a paridade com um validador externo só é checada se `jsonschema` estiver instalado (ver acima).
