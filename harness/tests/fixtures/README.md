# Fixtures provisorias

Dados sinteticos e provisorios, destinados exclusivamente aos testes dos schemas v1.
As referencias repo-relative em artifacts/ apontam para bytes sinteticos reais e
SHA-256 calculados sobre esses bytes. Os arquivos sao ASCII sem quebra de linha
final, para preservar os hashes entre checkouts Windows e Linux.
dataset.manifest_sha256 referencia o SHA-256 de artifacts/dataset-index.json.
Nao representam execucao, dataset cientifico, metrica medida nem autorizacao real.
Cada fixture valida contem x-provisional: true.

test_fixture_artifacts.py confere os SHA-256 desses seis arquivos. Isso e
integridade das fixtures de teste, nao funcao do validador H01, que so verifica
a declaracao (formato do hash e gramatica do caminho) e nao le arquivos.

- valid/: devem validar; run_manifest_planned.json retorna PENDENTE.
- invalid/: devem falhar com o codigo esperado em test_schemas.py. O arquivo
  not_json.json e deliberadamente invalido. Nao usar como manifesto real.
