# Fixtures provisórias

Dados **sintéticos e provisórios** (CONVENTIONS.md): servem só para exercitar os schemas
`*.v1`. Hashes como `a1a1…` não são de arquivos reais, `fixture/...` não existe, e nenhuma
métrica, valor observado ou autorização aqui é evidência. Cada fixture traz `"x-provisional": true`.

- `valid/`: devem validar. `run_manifest_planned.json` resulta em `PENDENTE`; as demais em `OK`.
- `invalid/`: devem resultar em `FAIL` com o código esperado (ver `harness/tests/test_schemas.py`).
