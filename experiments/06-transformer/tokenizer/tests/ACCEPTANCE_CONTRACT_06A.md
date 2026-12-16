# Contrato de aceitação 06A (issue #17): corpus PT-BR pequeno e tokenizador

> Contrato de aceitação escrito por sessão independente do executor, antes da implementação (base `798924f`). Os testes ao lado são a forma executável deste contrato e não devem ser editados pelo executor: mudança de contrato se pede à sessão de testes ou ao proprietário. Passar nos testes não aprova modelo, não autoriza fabricação nem merge.

Testes: `experiments/06-transformer/data/tests/test_acceptance_06a_data.py` (14) e `experiments/06-transformer/tokenizer/tests/test_acceptance_06a_tokenizer.py` (12). Stdlib, CPU, sem rede.

## Dados
- Manifestos DatasetManifest v1 (contrato D01 da #5) em `experiments/06-transformer/data/general/manifest.json` e `experiments/06-transformer/data/technical/manifest.json`, ambos sem erros em `harness.data.contract.validate_manifest`.
- Dois datasets separados: `dataset_id`, caminhos e hashes distintos; nenhum texto exato em comum.
- Splits `train`, `val`, `test` com papéis `train`, `validation`, `test`; `split_unit == "group"` com `group_key` (documento é a unidade); nenhum documento em mais de um split; mais de um documento no treino; treino maior que val e test; `line_ending == "lf"`; blocos `dedup` e `excluded` presentes.
- Licença: corpus geral `external`, `license.status == "verified"`, `spdx`, `terms_url` https e origem com URL; corpus técnico `synthetic` com `not_applicable_synthetic`. `training_on_holdout` e `contains_personal_data` falsos.
- Tamanho: cada corpus <= 50 MB; no Git, técnico <= 2 MB (obrigatório no Git) e geral <= 10 MB (se estiver no Git).
- Arquivos no Git: bytes e SHA-256 iguais ao manifesto, sem CR, sem BOM, com quebra final; `harness.data.audit.audit` sem erros; nenhum texto exato repetido dentro do corpus.
- Holdout: `open_split("test", purpose="train")` levanta `HoldoutAccessError`; `val` não abre para treino.
- Normalização preserva caixa, acentos, dígitos e símbolos técnicos.

## Tokenizador
- `experiments/06-transformer/tokenizer/tokenizer_api.py` com `load_tokenizer(path=None)`; objeto com `vocab_size`, `encode(str) -> list[int]`, `decode(list[int]) -> str`, `pad_id`, `bos_id`, `eos_id`. Roda só com stdlib.
- `300 <= vocab_size <= 32768`; três ids especiais distintos e dentro da faixa.
- Roundtrip exato `decode(encode(s)) == s` para 21 textos fixos (acentos em NFC e NFD, caixa, símbolos técnicos, JSON do contrato 01, CRLF, tab, NBSP, emoji, controle, literais como `<eos>`) e 300 strings aleatórias semeadas. NFC e NFD não são fundidos; caixa não é achatada.
- `encode` devolve lista de int em `[0, vocab_size)`, nunca um id especial, nunca mais tokens que bytes UTF-8; `encode("") == []`; determinístico entre cargas; texto repetitivo comprime abaixo de 0,6 token por byte.
- `decode` de id fora da faixa levanta `ValueError`.
- Relatório `experiments/06-transformer/tokenizer/reports/06a_tokenizer_report.json`: `artifact_path` (dentro de `tokenizer/`), `artifact_sha256` igual ao arquivo, `vocab_size`, `trained_on[]` só com `role == "train"` e `sha256` igual ao do manifesto, `metrics[dataset_id][split] = {bytes, tokens, bytes_per_token}`. O teste recalcula bytes e tokens dos splits presentes no Git e exige >= 1,5 bytes por token em validação.
