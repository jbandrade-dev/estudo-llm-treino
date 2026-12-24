# Contrato de aceitação da issue #41: reprodutibilidade binária do gerador JSONL

> Contrato de aceitação escrito por sessão independente do executor, antes da implementação (base `798924f`). Os testes ao lado são a forma executável deste contrato e não devem ser editados pelo executor: mudança de contrato se pede à sessão de testes ou ao proprietário. Passar nos testes não aprova modelo, não autoriza fabricação nem merge.

Teste: `tests/generator/test_acceptance_41_generator.py` (13 testes, stdlib, CPU).

## Entradas e saídas
- `engmath.generate.generate(base, train_n, val_n, test_n, stress_n, seed)` mantém a assinatura (kwargs opcionais são permitidos).
- Saída: `train.jsonl`, `val.jsonl`, `test.jsonl`, `stress.jsonl` e `manifest.json`, nada mais.
- Evidência: `reports/41/reproducibility.json`.

## Invariantes e gates
1. Serialização explícita: UTF-8 sem BOM, LF, quebra final, em qualquer plataforma. Nenhum byte CR.
2. Evidência histórica preservada: com seed 3407 o SHA-256 dos bytes brutos e o tamanho de cada split são os de `reports/01A/expected_splits.json` (fixados também no teste). Conteúdo e ordem das chaves dos registros não mudam.
3. Plataforma: sob Windows simulado (modo texto com `newline=None` vira CRLF e `encoding=None` vira cp1252) os bytes de todos os arquivos são idênticos aos do Linux. O simulador tem autoteste que reproduz o defeito.
4. `manifest.json` gerado mantém `generator_seed`, `counts`, `policy`, `template_split` e acrescenta `serialization = {"format": "jsonl", "encoding": "utf-8", "line_ending": "lf", "bom": false}`.
5. Mesma seed dá os mesmos bytes; seed diferente dá bytes diferentes; regravar na mesma pasta é idempotente.
6. Hash bruto e equivalência normalizada são coisas distintas: LF, CRLF, misto e sem quebra final têm quatro hashes brutos diferentes; o hash normalizado iguala só CRLF e misto ao LF, nunca o arquivo sem quebra final.
7. Arquivos históricos intactos (hash fixado, CRLF de checkout normalizado): `reports/01A/expected_splits.json`, `reports/01A/harness_data_audit.json`, `docs/data_audit_local.json`, `data/manifest.json`.
8. `reports/41/reproducibility.json`: `schema_version == "engmath_41_reproducibility/1"`, `seed == 3407`, `command`, `environments[]` com `platform` (`sys.platform`), `python`, `splits{train,val,test,stress: {sha256, bytes, records}}` e `manifest_sha256`. Exige pelo menos um ambiente `linux` e um `win32` (rodada real, não a simulação), todos com os hashes do item 2 e um único `manifest_sha256`, igual ao que o CI gera.
9. Fora de escopo: alterar `harness/data`, gates ou contratos.
