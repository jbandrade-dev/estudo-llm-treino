# 06C (#19): pré-treino pequeno, retomada e avaliação

Pré-treino do `CausalLM` da #18 com o tokenizer BPE 8192 e os corpora da #17, sob o Compute Budget e o
checkpoint da #8. Tudo roda em CPU; GPU só com autorização própria (`gpu_authorized: true`) e outra rodada.

| módulo | torch | conteúdo |
|---|---|---|
| `schedule.py` | não | warmup linear + cosseno até `min_ratio` |
| `batching.py` | não | fluxo `ids+[eos]` por documento, lote do passo `s` = `default_rng([seed, s])`, janelas de avaliação |
| `baselines.py` | não | uniforme, unigrama (add-1) e bigrama (Dirichlet → unigrama) por contagem, no mesmo tokenizer |
| `bpb.py` | não | BPB por corpus (`harness.eval`) e diferença pareada por bootstrap sobre documentos |
| `budget.py` | não | `compute_job/1` + `harness.compute.budget.check_budget`; recusa antes de treinar |
| `data.py` | não | splits via `harness.data.access.open_split`; `test` só com `purpose="evaluate"`, nunca no fluxo de treino |
| `memory.py` | não | memória estática exata (pesos, gradientes, AdamW) |
| `trainer.py` | sim | `LMTrainer` no protocolo do `harness.compute.runner`; blobs `torch.save` por sha256 |
| `evaluate.py` | sim | NLL por documento, cada token do texto alvo exatamente uma vez |
| `pretrain.py` | sim | CLI: orçamento → treino com checkpoint/resume → BPB pareado (val, e test com `--with-test`) |
| `throughput.py` | sim | tokens/s e pico de RSS por preset, um subprocesso por preset |

## Checkpoint e resume

O laço é o `harness.compute.runner.run` da #8: limites aplicados ao consumo **acumulado** (retomar com o
mesmo pedido não renova o orçamento), parada antes do limite com checkpoint, `BLOCKED`/`FAILED` explícitos.
O checkpoint é o `engmath-checkpoint/1` da #8; como o runner grava só JSON, `model`, `optimizer` e `rng`
são referências `{"blob": sha256}` a arquivos `torch.save` em `<ckpt_dir>/blobs/`, escritos antes do
checkpoint que os cita e conferidos por hash ao carregar (`BlobError` se faltar ou divergir). `scheduler`
guarda o passo do schedule; `cursor` é o próximo lote do amostrador. Retomar recusa checkpoint de outra
configuração de modelo, semente, lote, `seq_len` ou fluxo de dados.

Testes (`tests/test_train_torch.py`): 8 passos contínuos e 4 + retomada num treinador novo, só a partir do checkpoint, dão pesos
**bit a bit iguais**; descartar qualquer um dos 5 componentes no resume diverge; blob adulterado falha
fechado; orçamento acumulado bloqueia em passos e em tokens.

## BPB

`BPB = soma NLL (nats) / (ln 2 · bytes UTF-8 do texto)`. Cada documento é avaliado como `[bos] + ids`, com
todo token do texto como alvo uma vez (BOS/EOS/pad nunca são alvo), em janelas não sobrepostas de `seq_len`
(sem contexto entre janelas: o BPB do modelo é um pouco pessimista em documentos longos). Modelo e
baselines são avaliados nos **mesmos documentos e bytes**; a diferença `BPB(modelo) − BPB(baseline)` tem
IC 95 % por bootstrap pareado de documentos (diagnóstico, não gate). O `k` do bigrama é escolhido em `val`;
`test` (holdout) só é lido no fim, com `purpose="evaluate"`, e não participa de nenhuma escolha.

## Como rodar

```bash
# testes (CI: os de torch pulam)
PYTHONPATH=.:experiments/06-transformer python -m unittest discover -s experiments/06-transformer/train/tests -v
# perfil por preset (CPU)
python experiments/06-transformer/train/throughput.py --presets s5m m15m l30m --batch-size 8 --seq-len 256 \
    --out experiments/06-transformer/reports/06c_profile_cpu.json
# pré-treino; os comandos reais da corrida estão em ../reports/README.md
python experiments/06-transformer/train/pretrain.py --help
```

Testado com Python 3.11, torch 2.16.0 (PyPI) e NumPy 2.2.6.
