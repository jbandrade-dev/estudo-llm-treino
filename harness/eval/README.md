# harness/eval — avaliador independente e guardas de treino E01 (issue #6), provisório

Somente stdlib (Python 3), CPU, sem rede. Não importa o trainer (`train_kaggle.py`, TRL, Transformers, Unsloth,
PyTorch) nem o scorer legado `engmath/evaluate.py`; o teste `tests/science/test_independence.py` falha se isso mudar.
O cálculo e os testes do gate estatístico (Clopper–Pearson, `harness/eval/statistical/`, `tests/science/statistical/`)
são exclusivos da #25 e não estão aqui. Contrato novo sem ADR próprio (relatório `engmath_eval_report/0.1-provisional`).

## Módulos

| módulo | o que faz |
|---|---|
| `reference.py` | NLL causal t+1 independente (posição t pontua `labels[t+1]`, `-100` ignorado, média por token do lote) e BPB = soma NLL / (ln 2 × bytes UTF-8 do mesmo texto, sem normalização implícita). |
| `guards.py` | Guardas de preflight, cada uma pura e com resultado `PASS`/`FAIL`: `loss_matches_reference`, `causal_mask`, `label_mask`, `sampler_coverage`, `truncation` (+ `token_lengths`), `step_count`. `GuardLog.verdict()` só aprova guarda com `PASS` explícito: guarda exigida e não invocada, ou com qualquer outro status (`FAIL`, `SKIPPED`...), reprova, e uma reprovação não é apagada por um PASS posterior. `step_count` recusa épocas fracionárias (use `max_steps`); `sampler_coverage(..., min_full_epochs=1)` exige ver o treino inteiro. |
| `scorer.py` | Scorer do contrato EngMath-01 (`calculate` / `ask_clarification` / `reject`). Ausente = falha em todas as taxas (denominador é sempre o gold inteiro); JSON estrito; predição duplicada ou id desconhecido = `INVALID`; gold que o motor rejeita = erro; `unsafe_executions` separa execução indevida de rejeição segura do motor. Exatidão (args, `missing_fields`, `code`) é exata também no tipo JSON (`1930.0 != 1930`, `true != 1`) e só é pontuada quando o gold traz o campo; sem ele o caso é inelegível (denominador próprio, taxa `null`). No pareamento, ausente e JSON inválido valem 0 em todas as métricas, inclusive `safe`. `score_split` lê o gold pelo contrato #5 (`open_split(..., purpose="evaluate")`, que audita hash e vazamento antes de ler). |
| `paired.py` | Comparação pareada (mesmos ids, ou erro), diferença com IC por bootstrap pareado, contagens discordantes, IC de taxa e de BPB por bootstrap sobre documentos. Diagnóstico, semente fixa. |
| `cli.py` | `python -m harness.eval score|paired`. |

## Lições BEE/Manacá cobertas (mutações que os testes provam detectar)

Deslocamento duplo de labels; média de médias em vez de média por token; prompt/padding pontuados; EOS ausente;
atenção bidirecional; amostragem com reposição; exemplo descartado; id estranho no sampler; completion truncada;
contagem de steps errada ou `world_size` ignorado; orçamento abaixo de 1 época quando exigido; guarda não invocada;
predição ausente; JSON com chave duplicada/NaN/texto extra; geometria executável errada; execução sem entrada segura;
gold errado; predição duplicada; ids divergentes no pareamento; split de treino usado para avaliar; dataset
adulterado (hash); import do trainer ou do scorer legado.

## Comandos (CPU, na raiz do repositório)

```
python -m harness.eval score MANIFEST.json test PRED.jsonl [--out report.json] [--base-dir RAIZ]
python -m harness.eval paired MANIFEST.json test PRED_BASE.jsonl PRED_LORA.jsonl --metric functional
python -m unittest discover -s tests/science -t tests/science      # com PYTHONPATH=.:tests/science
```

`PRED.jsonl`: uma linha `{"id": ..., "response": "<texto do modelo>"}` por caso (mesmo formato de
`predict_kaggle.py`). Exit 0 = OK, 1 = FAIL/INVALID, 2 = uso.

## Como o preflight do Kaggle (#9/#10) usa as guardas

Antes de qualquer GPU, num lote real e com o tokenizer real: `truncation(token_lengths(...), max_length=...)` em
todo o treino; `label_mask` num exemplo colado pelo collator; `loss_matches_reference` com os logits e a loss que o
trainer reporta para o mesmo lote; `causal_mask` com o forward do modelo em CPU/GPU; `sampler_coverage` com os ids
que o dataloader entregou; `step_count` com `per_device_batch`, `grad_accum`, `world_size` e `max_steps` reais.
Grave `GuardLog.verdict()` junto do RunManifest. Este PR não altera `train_kaggle.py` (fora do escopo da #6).

## Limitações

- Mutante equivalente conhecido: em `sampler_coverage`, a checagem "época não viu ids" é implicada pelas de repetição
  e de id estranho numa época cheia; desligá-la sozinha não muda nenhum resultado (mantida pela mensagem).

- Convenção de steps declarada (ceil por micro-lote e por acumulação); versões de Transformers que descartam o
  resto da acumulação darão diferença real que a guarda vai apontar: confirmar no preflight, não ajustar a guarda.
- `causal_mask` perturba tokens futuros com `(t+1) mod V`; um vazamento que só apareça para tokens específicos
  pode escapar. Testar mais de um corte e mais de uma sequência no preflight real.
- As fixtures da #5 só têm `label.action`: com elas, args/equivalência funcional e exatidão de `code`/`missing_fields`
  ficam com denominador 0 (reportado como `null`, não como 100%). O smoke n=100 usa o gerador determinístico em memória, sem `data/` nem holdout real.
- IC por bootstrap é diagnóstico; n=100 é smoke/regressão, não evidência de meta. Gate estatístico: #25.
