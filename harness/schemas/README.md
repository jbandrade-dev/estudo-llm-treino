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

## Regras de validação e contrato (revisões REV03 e REV03-R2)

- **Números exatos e limitados (R2-01).** `load_json_strict` não converte números para `float`: inteiros viram `int` e
  números com fração ou expoente viram `Decimal` exato. Assim `30.000000000000001` continua fracionário (`E_TYPE` em
  contador), `900.00000000000001 > 900` (`E_BUDGET_EXCEEDED`), `1e-19 > 0` e `9007199254740993.0` continua
  `9007199254740993`. `3.0`, `30.000` e `3e1` continuam inteiros, como no draft. Rejeitados com `E_INVALID_JSON`:
  `NaN`, `±Infinity`, token com mais de 400 caracteres (limite de recurso) e qualquer valor não nulo fora da faixa de
  **double normal**, isto é, magnitude acima de `DBL_MAX` (`1e999`, e também `1.7976931348623158e308`, que um
  `float` arredondaria para `DBL_MAX`) ou abaixo de `DBL_MIN ≈ 2.2250738585072014e-308` (`1e-999`, `-1e-999`, os
  subnormais como `5e-324`). Underflow **não** vira `0.0` em silêncio. Se virasse, um consumidor `float` aceitaria
  `cost=1e-999` com `max_cost=0`, ou `threshold=1e-999` como zero. Zero exato em qualquer grafia (`0`, `-0.0`, `0E-999`)
  é aceito. A faixa vale para todo número, inclusive em extensões `x-*`. Dentro dela o valor de referência do
  contrato é o decimal exato. Não se exige que todo decimal seja representável em binário, e um consumidor `float`
  deve tratar arredondamento como divergência própria. Pela API (`validate_document`), `float`/`Decimal`/`int` não
  finitos dão `E_NON_FINITE`, e os fora da faixa dão `E_RANGE`.
- **Contadores inteiros.** `steps/tokens/retries`, `max_steps/max_tokens/max_retries` e `seed` são `integer >= 0`
  (inteiro pelo valor, como no draft: `3.0` sim, `3.0000000000000001` e booleano não). `seconds/cost` e seus limites
  podem ser fracionários.
- **Unicode válido (R2-02/F07).** Surrogate isolado (`\ud800`…`\udfff` sem par) em qualquer chave ou valor, inclusive
  `x-*`, é `E_INVALID_UNICODE`, também pela API. Par válido (emoji, fora do BMP) é aceito. A CLI `--format json` usa
  `ensure_ascii`, então a saída é JSON ASCII parseável em qualquer stdout, mesmo com o caminho do erro contendo
  surrogate, e o Unicode válido volta idêntico no parse. `--format text` escapa como `\uXXXX`. Nenhum dos dois produz
  traceback.
- **Texto significativo e controles (R2-03).** Conjuntos explícitos em `validate.py`, repetidos literalmente nos schemas:
  - *vazio semântico* (`NONBLANK_PATTERN`): é preciso ao menos um caractere fora de C0/C1 (`U+0000–001F`,
    `U+007F–009F`, inclusive NUL, BEL, `U+001C`, NEL `U+0085`), espaços Zs, `U+2028/2029`, formato/ignoráveis do BMP
    (soft hyphen, ZWSP/ZWNJ/ZWJ/LRM/RLM, controles bidi, MVS `U+180E`, word joiner, seletores de variação, CGJ,
    preenchedores Hangul, BOM…), braille em branco `U+2800` e não caracteres. O que só tem esses caracteres conta
    como vazio e recebe o mesmo código de ausência (`E_MISSING_AUTHORIZATION`, `E_MISSING_METRIC`, `E_MISSING_DATASET`
    ou `E_SIZE`).
  - *texto livre* (`$defs/text`: `source`, `hypothesis`, `reason`, `limitations`…): tab/LF/CR permitidos. Demais
    C0/C1, controles bidi (embedding, override, isolate) e não caracteres dão `E_INVALID_FORMAT`.
  - *nome/identificador* (`$defs/name`: identidades, modelos, métricas, revisões): nenhum controle (nem tab/LF),
    separador de linha, formato ou ignorável, mesmo embutido (`fixture-<ZWSP>executor` e `fixture-<NUL>executor` dão
    `E_INVALID_FORMAT`). Espaço interno é permitido.

  Não há detector universal de homóglifos: `а` cirílico e `a` latino são nomes distintos.
- **Identidade declarada (R2-04).** Primeiro a gramática de nomes rejeita invisíveis e controles do BMP. Depois
  `_identity_key` aplica NFKC, colapso de espaços Unicode, remoção de ignoráveis (inclusive fora do BMP, como tags
  `U+E0000…` e seletores suplementares) e casefold. Chaves iguais dão `E_REVIEWER_NOT_INDEPENDENT`. A verificação compara
  **declarações**: chaves diferentes não provam pessoas ou agentes diferentes, e nada é autenticado.
- **Caminhos repo-relative portáteis (R2-05).** Todo `path` (`$defs/path`, `validate.PATH_PATTERNS`, até 4096
  caracteres) usa só `/`. Rejeitados com `E_INVALID_PATH`:
  - caminho absoluto (`/x`, `D:/x`), relativo a drive (`D:x`), UNC e prefixo de dispositivo (`\\?\`);
  - `\`, segmento vazio ou `/` final, segmentos `.` e `..`;
  - segmento terminado em `.` ou espaço (aliases que o Windows remove: `train.jsonl.` e `train.jsonl␠` abrem o mesmo
    arquivo que `train.jsonl`) e `~` seguido de dígito (nome curto 8.3);
  - os caracteres `"*:<>?|` (inclusive fluxo NTFS `:stream`), controles, formato/ignoráveis e espaços não ASCII;
  - dispositivos reservados do Windows em qualquer segmento e caixa, com ou sem extensão (`CON`, `PRN`, `AUX`, `NUL`,
    `COM0–9`, `LPT0–9`, `COM¹²³`, `LPT¹²³`, `CONIN$`, `CONOUT$`).

  `console.txt`, `com10.txt`, `.holdout.jsonl` e `a~b` continuam válidos. A gramática é sintática e portátil. H01 não
  acessa o sistema de arquivos e não exige dados científicos fisicamente presentes. Camadas de integridade
  (#27, #6, #25) devem resolver o caminho relativo à raiz do repositório com estas mesmas regras e verificar
  existência e bytes.
- **Treino × holdout.** Além de `holdout_used_for_training=false`, é `E_HOLDOUT_TRAINING` quando um arquivo `holdout`
  tem o mesmo `sha256` ou o mesmo caminho, comparado após NFKC e casefold (a gramática já excluiu `\`, `.`/`..` e os
  aliases), que um arquivo `train`. A regra detecta só colisão *declarada e conhecida*. Não prova ausência de vazamento
  por conteúdo, quase-duplicatas ou derivados.
- **Ausência em `observed`.** `retries`/`cost` ausentes significam *não informado* (desconhecido), não zero, e não provam
  que o orçamento foi respeitado. `COMPLETED` exige a lista `artifacts`, mas ela pode ser vazia: não se exige artefato de
  toda corrida sem decisão explícita (pendente de ADR/issue de avaliação).
- **Validação de schema ≠ integridade de artefato.** O validador H01 verifica só a *declaração*: formato do hash,
  gramática do caminho e regras cruzadas. Ele não lê os arquivos referenciados, não confere hash nem existência e não
  verifica autorização real ou gates estatísticos (ADR-0003). Isso pertence a camada posterior (#27/#6/#25).
  `harness/tests/test_fixture_artifacts.py` confere os hashes das seis fixtures sintéticas. É um teste das fixtures,
  não uma função do validador. Hash conferido não prova execução nem autoriza GPU.

### Classes de caracteres e ECMA-262 (R2-06)

Os `pattern` usam só classes explícitas com escapes `\uXXXX` (BMP), `\\` e `\$`, sem `\s`, `\d`, `\w`, `\b`, `\p` nem
`.` fora de classe. Esses atalhos têm significados diferentes em ECMA-262 e em Python `re`. Por exemplo, `U+0085` e
`U+001C` são `\s` em Python, mas não em ECMA. Com classes explícitas, o conjunto aceito é o mesmo em Python, em
`jsonschema` e num validador ECMA, com ou sem flag `u`. `test_patterns_use_only_ecma_and_python_identical_syntax`
garante a sintaxe, e `test_ecma_whitespace_differences_are_explicit` cobre os casos divergentes. `$` é fim de texto,
como em ECMA (ver abaixo).

### Paridade com o draft 2020-12

`minischema.py` tem o mesmo resultado estrutural que `Draft202012Validator` para as palavras-chave usadas
(`integer` aceita `3.0`; `uniqueItems` usa igualdade JSON; `pattern` é busca sem âncora implícita). Divergências deliberadas:

1. `$` em `pattern` significa fim de texto (ECMA-262), então `"<hash>\n"` é rejeitado; o `jsonschema` em Python usa `re` e o aceitaria.
2. NaN/Infinity não são números válidos (o `jsonschema` em Python os aceita como `number`).
3. Regras procedurais além do schema (não expressáveis no draft): `E_BUDGET_EXCEEDED`, `E_NON_FINITE`, faixa de double
   normal (`E_RANGE`/`E_INVALID_JSON`), `E_INVALID_UNICODE`, métricas planejadas ⊆ reportadas, colisão treino×holdout,
   independência do revisor.
4. `Decimal` inteiro pelo valor (`Decimal("30.0")`, vindo do JSON bruto) é `integer` aqui. O `jsonschema` em Python só
   reconhece `int` e `float` integral. Por isso a paridade diferencial usa os documentos como `float`/`int`.

O schema inteiro é inspecionado antes de validar: palavra-chave não suportada em qualquer ramo levanta `SchemaError`.
`test_schemas.DraftParityTests` compara com `jsonschema` quando instalado (senão é ignorado, não é CI obrigatório).

## Catálogo de erros (`engmath-validation-errors/1`)

Códigos estáveis em `validate.ERROR_CODES`. Principais: `E_MISSING_HASH`, `E_MISSING_DATASET`,
`E_MISSING_AUTHORIZATION`, `E_MISSING_METRIC`, `E_INVALID_HASH`, `E_VALUE_NOT_ALLOWED`, `E_HOLDOUT_TRAINING`,
`E_GPU_NOT_AUTHORIZED`, `E_BUDGET_EXCEEDED`, `E_NON_FINITE`, `E_REVIEWER_NOT_INDEPENDENT`, `E_UNSUPPORTED_SCHEMA_VERSION`.
`E_INVALID_UNICODE`, `E_INVALID_PATH`, `E_INVALID_FORMAT` e `E_RANGE` (inclusive fora da faixa em documento já
carregado). Mudar o significado de um código exige nova versão do catálogo. `E_NON_FINITE`, `E_INVALID_UNICODE`,
`E_INVALID_PATH` e `E_INVALID_FORMAT` são acréscimos. `E_INVALID_JSON` passou a cobrir explicitamente underflow e
tokens longos, que antes eram aceitos e arredondados. Isso restringe a aceitação, mas não muda o significado
("JSON não aceitável como entrada").

## Testes

```
python -m unittest discover -s harness/tests -v
python -m pytest harness/tests        # opcional, se pytest estiver instalado
```

As regressões REV03-R2 testam por dois caminhos independentes. Pelo **JSON bruto** (arquivo, `validate_file`), com
números como texto e escapes `\ud800`. Pela **API** (`validate_document` com `float`/`Decimal`/`int`/`str`). A CLI é
testada em subprocesso com `PYTHONIOENCODING=ascii` (estrito): a saída precisa ser ASCII puro, parseável e sem
traceback.

Fixtures em `harness/tests/fixtures/` são sintéticas e provisórias. Não há dependência de `jsonschema`:
`minischema.py` implementa o subconjunto usado e levanta erro para palavra-chave desconhecida. Os `.schema.json`
seguem JSON Schema padrão; a paridade com um validador externo só é checada se `jsonschema` estiver instalado (ver acima).
