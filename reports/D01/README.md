# D01 / #41: reprodutibilidade binária do gerador JSONL

## Origem da diferença

`engmath/generate.py` abria os JSONL com `open("w", encoding="utf-8")` sem
`newline`. Em modo texto o Python traduz cada `\n` para `os.linesep`: LF no
Linux, CRLF no Windows. Mesma seed, mesmos registros, bytes e SHA-256
diferentes. A investigação preparatória na issue (comentário do proprietário)
reproduziu o mecanismo com um microteste no Windows (36 bytes CRLF contra 34 LF).

## Contrato de serialização (novos artefatos)

- UTF-8 sem BOM.
- Um objeto por linha: `json.dumps(obj, ensure_ascii=False, separators=(",", ":"))`.
- Toda linha termina em LF (`\n`), inclusive a última.
- Arquivo aberto com `newline="\n"`, o que desliga a tradução em qualquer SO.

Implementação: `engmath/serialization.py` (`write_jsonl`, `dumps_record`,
`write_text_lf`). O gerador usa `newline=NEWLINE` direto no laço, para não mudar
a ordem de consumo do RNG.

## Hash bruto e equivalência normalizada

| Medida | Função | Uso |
|---|---|---|
| SHA-256 bruto | `sha256_raw` | Única evidência registrada em manifestos |
| SHA-256 normalizado | `sha256_lf_normalized` | Afirma só equivalência após CRLF/CR → LF e LF final |
| Formato efetivo | `line_ending_profile` | `lf`, `crlf`, `cr`, `mixed` ou `none`, LF final, BOM |

`tests/test_serialization.py` cobre LF, CRLF, misto, CR isolado, sem LF final,
BOM e UTF-8 inválido: os hashes brutos dos seis casos são todos distintos e os
normalizados são todos iguais ao bruto do caso LF. Normalizar nunca reescreve um
hash registrado.

## Preservação do histórico

Os bytes LF que o Linux já gerava são exatamente os novos bytes canônicos. Por
isso não há nova versão de serialização nem migração: os hashes de
`reports/01A/expected_splits.json` e de `data/manifest.json` continuam valendo
sem alteração. `data/manifest.json` histórico não termina em LF; o gerador
mantém esses bytes (só deixa de traduzir `\n`).

## Evidência

- `linux_evidence.json`: ficha gerada por `collect_evidence.py` no Linux.
- `windows_evidence.json`: mesma ficha gerada no Windows (PC do proprietário).
- `tests/test_generate_reproducible.py`: gera os quatro splits e confere bytes e
  SHA-256 contra `expected_splits.json`, nativo e com emulação do modo texto do
  Windows (`newline=None` vira CRLF). Contraprova: com o `generate.py` anterior
  o teste emulado falha.

Reproduzir: `python reports/D01/collect_evidence.py --out <arquivo.json>`
(código de saída 1 se algum split divergir). Clones no Windows devem usar
`core.autocrlf=false` para que os arquivos versionados também não sejam
convertidos no checkout.
