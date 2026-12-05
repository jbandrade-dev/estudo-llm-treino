# harness/data — contrato de dados D01 (issue #5), provisório

Contrato versionado de dataset: `DatasetManifest v1` (`dataset_manifest/1`), auditoria, acesso a splits e normalização
só no treino. Somente stdlib (Python 3), CPU, sem rede. Contrato novo, sem ADR próprio: alterar campos exige nova
versão (`.v2.`) e, se afetar outro agente, ADR. Publicar este contrato é um checkpoint de coordenação, não PASS, merge
nem promoção de modelo. Base: `d5000afd` (main com #42; o CLAIM original partiu de `1eff35ec`).

## Princípios

1. **O SHA-256 dos bytes brutos é a autoridade de integridade.** CRLF e LF dão hashes diferentes e isso é registrado,
   nunca normalizado em silêncio. `sha256_lf_normalized` existe só para afirmar equivalência semântica entre CRLF e
   LF; não substitui `sha256` e a auditoria recusa a troca.
2. **Novos artefatos usam serialização portátil:** UTF-8, sem BOM, LF, chaves ordenadas, quebra de linha final
   (`serialization.line_ending=lf`). Um dataset CRLF existente é descrito como `crlf`, não convertido.
3. **Licença bloqueia.** Fonte `external` sem `license.status=verified` (com `spdx` e `terms_url`) é bloqueada
   (`E_LICENSE_BLOCKED`). Dado `synthetic` declara `not_applicable_synthetic` com justificativa.
4. **Proveniência explícita.** `provenance.origin_verified=false` gera aviso `W_ORIGIN_UNVERIFIED`: os hashes provam os
   bytes descritos, não a origem.
5. **Holdout nunca treina.** `authorization.training_on_holdout` só aceita `false`; `access.open_split(...,
   purpose="train")` em split `test`/`holdout` levanta `HoldoutAccessError`. Finalidade x papel: `train`→train, `validate`→validation, `evaluate`→validation/test/holdout; qualquer outra combinação falha. `open_split` confere bytes e SHA-256 antes de ler. É convenção de código: não há controle de
   acesso do sistema de arquivos.
6. **Ausência de achado não é prova.** Duplicata exata ausente não prova ausência de quase-duplicatas. A busca é
   MinHash-LSH sobre shingles de 3 palavras, com limiar (`dedup.near_threshold`, padrão 0,8); se for interrompida por
   limite de pares, o resultado é `E_NEAR_INCOMPLETE` (inconclusivo), nunca OK.

## Manifesto

Caminhos (`splits[].path`, `normalization.stats_path`) são relativos à raiz do repositório, como no RunManifest e na
auditoria de CI (`..`, absolutos, `\`, nomes reservados do Windows e `//` são rejeitados). Dados privados fora do Git
usam `--base-dir`/`base_dir` para indicar a raiz. Campos obrigatórios: `schema_version, dataset_id, revision,
provenance(kind, origin, origin_revision, transform_version, collection_date, origin_verified), license(status,
justification), authorization(source, training_on_holdout=false, contains_personal_data=false), serialization(format,
encoding, line_ending, bom=false), split_unit(record|group), id_key, text_key, class_key, splits[name, role, path,
sha256, bytes, records, classes]`. Opcionais: `group_key`, `group_note`, `coverage.min_per_class`, `dedup`, `excluded`,
`normalization(fit_split, fields, stats_path, stats_sha256)`, `provenance.seed/command`, `splits[].sha256_lf_normalized` (só diagnóstico) e `splits[].line_ending` (serialização efetiva de cada arquivo, preenchida por `fill-manifest`; vale sobre `serialization.line_ending`, que é o padrão).

- `split_unit=group` exige `group_key` e o mesmo grupo/documento em apenas um split (`E_LEAK_GROUP`).
- `split_unit=record` exige `group_note` justificando a ausência de grupo (caso do gerador seed 3407, que usa templates
  de superfície disjuntos mas não grava id de grupo).
- `role`: `train`, `validation`, `test`, `holdout`, `stress`. `test`, `holdout` e `stress` têm a mesma guarda de acesso (só `purpose="evaluate"`). O RunManifest v1 não tem `stress`: em `to_run_manifest_dataset` ele sai como `holdout`.

## Comandos (CPU, na raiz do repositório)

```
python -m harness.data fill-manifest MODELO.json --out MANIFEST.json [--base-dir RAIZ]
python -m harness.data audit MANIFEST.json [--base-dir RAIZ] [--format text|json]
python -m harness.data run-dataset MANIFEST.json      # bloco `dataset` do RunManifest v1
```

`fill-manifest` só lê os dados e calcula `sha256, bytes, records, classes` (e `sha256_lf_normalized` se há CRLF). Exit 0
= OK, 1 = FAIL, 2 = uso (argparse). `OK` é resultado da auditoria do dataset, não aprova modelo nem dados.

## Códigos de erro da auditoria

`E_SCHEMA, E_INVALID_JSON, E_LICENSE_BLOCKED, E_SPLITS, E_PATH, E_GROUP_MISSING, E_NORMALIZATION, E_MISSING_FILE,
E_HASH_MISMATCH, E_SIZE_MISMATCH, E_COUNT_MISMATCH, E_LINE_ENDING_MISMATCH, E_LINE_ENDING_MIXED, E_BOM,
E_FINAL_NEWLINE, E_BLANK_LINE, E_ENCODING, E_FIELD_MISSING, E_DUP_ID, E_DUP_EXACT, E_LEAK_ID, E_LEAK_EXACT,
E_LEAK_NORMALIZED, E_LEAK_GROUP, E_LEAK_NEAR, E_NEAR_INCOMPLETE, E_COVERAGE`. Aviso: `W_ORIGIN_UNVERIFIED`.

## Interface para consumidores (#6, #8, #12, #14, #16, #17)

```python
from harness.data import access, contract, normalize
rows = access.open_split("caminho/manifest.json", "train", purpose="train")   # confere o hash bruto antes de ler
held = access.open_split("caminho/manifest.json", "test", purpose="evaluate")  # só o avaliador
dataset_block = contract.to_run_manifest_dataset("caminho/manifest.json")      # vai em run_manifest.dataset
stats = normalize.fit_train_stats(rows, ["width_mm"], role="train", source_sha256=SHA_DO_TREINO)
```

- **#6 (avaliador):** use `purpose="evaluate"` para holdout e chame `audit` antes de pontuar; hash inválido ou vazamento
  é FAIL, não aviso.
- **#8 (compute):** o bloco `dataset` do RunManifest vem de `to_run_manifest_dataset`; `manifest_sha256` é o hash dos
  bytes brutos do arquivo de manifesto.
- **#12/#14/#16/#17:** consumem splits por `open_split`; normalização é ajustada só em `role=train`
  (`fit_train_stats` recusa outros) e a auditoria confere que `stats` vêm do hash do treino declarado.

## Fixtures

`tests/data/fixtures/synthetic_v1/`: 20 registros sintéticos escritos à mão (sem dados reais, sem holdout real, sem
caminhos privados), com grupos disjuntos. O `.gitattributes` da pasta (`* -text`) impede conversão de finais de linha
no checkout. O manifesto é reproduzível byte a byte: `fill-manifest manifest.template.json`.

## Limitações e decisões que dependem de aceite humano

- Os JSONL de `data/` não estão no Git e a origem da cópia local inventariada não foi comprovada; este PR **não**
  publica manifesto desses dados. Um manifesto real exige gerar/localizar os arquivos e registrar `origin_verified`.
- O gerador (`engmath/generate.py`) escreve LF, mas a cópia local tem CRLF: hashes por bytes brutos não coincidem entre
  as duas. Decidir se o gerador passa a emitir LF fixo (muda o gerador, fora do escopo da #5 sem decisão) ou se o
  manifesto registra o formato efetivo (o que este contrato permite).
- `audit:manifests-scientific` do bootstrap #4 continua provisória (REV04 R2): este contrato não a usa como gate.
- Quase-duplicata é probabilística e dependente do limiar; o limiar padrão 0,8 não foi calibrado em dados reais.
- Garantia de holdout selado é por convenção de código, sem controle de acesso do sistema.
- ADR-0006 segue ACEITO: VALIDADO exige revisão independente deste PR e é decisão posterior.
