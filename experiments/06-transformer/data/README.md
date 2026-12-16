# 06A — corpora PT-BR da trilha 06 (issue #17)

Dois corpora pequenos, separados, no contrato `dataset_manifest/1` da #5 (`harness/data`). Split por documento/grupo,
dedup antes do split, holdout (`test`) acessível só com `purpose="evaluate"`. CPU, sem rede no uso.

| Corpus | `dataset_id` | Origem | Licença | train / val / test (registros) | Bytes no Git |
|---|---|---|---|---|---|
| `general/` | `ptbr-machado` | Machado de Assis, *Obra Completa* (pacote NLTK `machado`, sha256 `772463b1…acce9`), só romance + contos | domínio público (autor morto em 1908; Lei 9.610/98 art. 41; índice NLTK `license="Public Domain"`) | 3746 / 430 / 602 | ~9,1 MB |
| `technical/` | `technical-synth-ptbr` | `build_technical.py` (24 famílias de modelos de texto de engenharia, seed 20261216) | sintético, sem terceiros | 1080 / 180 / 180 | ~0,8 MB |

## Como consumir (#19)

```python
from harness.data import access
train = access.open_split("experiments/06-transformer/data/general/manifest.json", "train", purpose="train")
val   = access.open_split("experiments/06-transformer/data/general/manifest.json", "val", purpose="validate")
test  = access.open_split("experiments/06-transformer/data/general/manifest.json", "test", purpose="evaluate")  # só avaliação
texts = [r["text"] for r in train]
```

Registros: `general` = `{"id", "doc", "category", "text"}` (blocos de parágrafos consecutivos de até ~2000 caracteres,
parágrafos separados por `\n`); `technical` = `{"id", "family", "text"}`. `open_split` roda a auditoria completa antes
de devolver dados (cerca de 10 s no `general`).

## Reproduzir

```bash
curl -sSfo /tmp/machado.zip https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/machado.zip
python experiments/06-transformer/data/build_corpus.py --zip /tmp/machado.zip
python experiments/06-transformer/data/build_technical.py
for c in general technical; do
  python -m harness.data fill-manifest experiments/06-transformer/data/$c/manifest.template.json --out experiments/06-transformer/data/$c/manifest.json
  python -m harness.data audit experiments/06-transformer/data/$c/manifest.json
done
python -m engmath.generate --out /tmp/engmath_data --seed 3407
python experiments/06-transformer/data/contamination_report.py --engmath-dir /tmp/engmath_data
```

O `build_corpus.py` confere o SHA-256 fixado do zip; a saída é byte a byte idêntica à commitada.

## Normalização (`machado-ptbr/1`)

cp1252 → UTF-8, CRLF → LF, NBSP → espaço, NFC; cabeçalho de catálogo removido (título, "Texto-fonte", edição,
"Publicado originalmente…"); linhas de um parágrafo unidas por espaço; dedup global exata de parágrafos com ≥ 80
caracteres (17 removidos). **Caixa, pontuação, símbolos e a ortografia da edição (pré-Acordo de 1990, ex.
"eloqüência", "idéia") são preservados.** Nenhuma normalização acontece no tokenizer.

## Evidência (`reports/06a_data_report.json`, `general/build_report.json`)

- `harness.data audit`: OK nos dois manifestos; vazamento exato/normalizado/grupo/quase-duplicata (MinHash, limiar
  0,8, busca completa) = 0.
- 13-gramas de palavras compartilhados com o train: `general` val 11 de 125.817, test 16 de 173.803 (expressões e
  citações recorrentes do autor); `technical` 0.
- 8-gramas compartilhados com o EngMath-01 (seed 3407, train/val/test/stress gerados localmente): 0.
- Nenhum texto exato comum entre `general` e `technical`.

## Limitações

- Corpus pequeno (~1,7 M tokens no train geral): suficiente para estudo de arquitetura 5–30M, não para fluência.
- Um único autor do século XIX: estilo, vocabulário e ortografia não representam o PT-BR atual; BPB neste corpus
  não mede qualidade em texto técnico moderno.
- O texto vem da edição Nova Aguilar (1994) digitalizada pelo MEC; a proveniência é o pacote NLTK (hash fixado), não
  uma conferência com o impresso.
- Split por obra estratificado por categoria (romance/contos); `val` e `test` têm 1 romance cada.
- O corpus técnico é de modelos de texto: val/test usam famílias não vistas no treino (mede generalização de
  formato, não conhecimento de engenharia). Valores são calculados, mas não revisados por especialista.
- Ausência de achado de quase-duplicata é probabilística (ver `harness/data/README.md`).
