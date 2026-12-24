# #41: reprodutibilidade binária do gerador JSONL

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

Implementação: `engmath/serialization.py` (`dumps_record`, `write_text_lf`,
constantes). O gerador abre cada split com `encoding="utf-8", newline="\n"`.
`manifest.json` gerado passa a ter LF final e a chave
`"serialization": {"format": "jsonl", "encoding": "utf-8", "line_ending": "lf", "bom": false}`.

## Hash bruto e equivalência normalizada

Usa `harness.data.hashing` (sem alterá-lo): `sha256_bytes` é o hash bruto, a
única evidência registrada; `lf_normalized_sha256` (CRLF → LF) só afirma
equivalência; `line_endings` descreve o formato efetivo (`lf`, `crlf`, `mixed`,
`none`, LF final, BOM). `tests/test_serialization.py` deriva LF, CRLF, misto e
sem quebra final dos bytes do gerador: os quatro hashes brutos são distintos;
o normalizado de LF, CRLF e misto iguala o bruto LF; sem quebra final continua
diferente; os quatro casos parseiam nos mesmos registros.

## Preservação do histórico

Os bytes LF que o Linux já gerava para os quatro splits são exatamente os
novos bytes canônicos. Por isso os JSONL não ganham nova versão nem migração:
os hashes de `reports/01A/expected_splits.json` continuam valendo sem alteração.
Só o `manifest.json` gerado muda (chave `serialization` e LF final); o
`data/manifest.json` versionado é evidência histórica e não é reescrito.

## Evidência

- `reproducibility.json`: um ambiente por `sys.platform` (`linux`, `win32`),
  cada um com SHA-256, bytes e registros dos quatro splits e o hash do manifesto,
  escrito por `collect_evidence.py`.
- `tests/test_generate_reproducible.py`: gera os quatro splits e confere bytes e
  SHA-256 contra `expected_splits.json`, nativo e com emulação do modo texto do
  Windows (`newline=None` vira CRLF, `encoding=None` vira cp1252). Contraprova: com o `generate.py` anterior
  o teste emulado falha.

Reproduzir: `python reports/41/collect_evidence.py`
(código de saída 1 se algum split divergir). Clones no Windows devem usar
`core.autocrlf=false` para que os arquivos versionados também não sejam
convertidos no checkout.
