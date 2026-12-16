# 06A — tokenizer da trilha 06 (issue #17)

BPE byte-level em Python puro (stdlib), sem perdas, treinado só nos splits `train` de `data/general` e
`data/technical`. Artefato: `artifacts/bpe8k.json` (vocab 8192). Relatório: `reports/06a_tokenizer_report.json`.

## Contrato (combinado com #18/#19)

```python
import sys; sys.path.insert(0, "experiments/06-transformer")
from tokenizer import load_tokenizer        # ou: tokenizer/tokenizer_api.py com só tokenizer/ no sys.path
tok = load_tokenizer()                      # sem argumento: artefato commitado
tok.vocab_size == 8192
tok.pad_id, tok.bos_id, tok.eos_id == 0, 1, 2
ids = tok.encode(text)                      # list[int] em [3, 8192); nunca emite pad/bos/eos; sem BOS/EOS automático
tok.decode(ids) == text                     # para qualquer str (inclusive surrogates isolados)
```

- ids 3..258 = bytes crus; ≥ 259 = merges na ordem de treino. `decode` ignora ids especiais, recusa ids fora de
  `[0, vocab_size)` (`ValueError`) e não inteiros/bool (`TypeError`); bytes UTF-8 inválidos viram `U+FFFD`.
- Pré-tokenização (`bpe.PRETOKEN_PATTERN`): letras com espaço opcional, **cada dígito isolado**, pontuação/símbolos com
  espaço opcional, espaços. Caixa e símbolos nunca são normalizados.
- Treino determinístico: maior contagem, empate pelo menor par; `min_frequency=2`.

## Reproduzir

```bash
python experiments/06-transformer/tokenizer/train_tokenizer.py   # ~50 s em CPU; reescreve artefato e relatório
```

## Resultados (bytes/token)

| Corpus | train | val | test |
|---|---|---|---|
| `ptbr-machado` | 4,00 | 3,93 | 3,89 |
| `technical-synth-ptbr` | 2,29 | 1,77 | 1,78 |

7794 de 7933 merges aparecem no train. Val/test só medem compressão; nada foi ajustado neles.

## Limitações

- Vocabulário dominado por Machado de Assis: texto técnico comprime pior (dígitos isolados de propósito, símbolos
  raros e maiúsculas acentuadas viram bytes). Para SFT técnico pode valer retreinar com mais texto técnico.
- Python puro: encode ~3–4 MB/s em CPU (medido no val geral); suficiente para 06, não para corpora grandes.
