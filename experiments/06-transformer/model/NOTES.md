# 06B (#18): transformer causal próprio

Decoder-only, pre-norm, em PyTorch, com referência NumPy do forward.

| módulo | precisa de torch | conteúdo |
|---|---|---|
| `config.py` | não | `GPTConfig`, `PRESETS`, `param_shapes`, `count_params` exato |
| `numpy_ref.py` | não | forward e cross-entropy em NumPy, mesmos nomes do `state_dict` |
| `data_utils.py` | não | `TokenizerProtocol` (combinado com a #17), `ByteTokenizer` fixture, `shift_targets` |
| `gpt.py` | sim | `CausalLM` (RMSNorm, atenção causal SDPA, GQA e RoPE opcionais, MLP GELU-tanh, head amarrada) |
| `bigram.py` | sim | `BigramLM`, baseline trivial |
| `smoke.py` | sim | tabela de parâmetros, tempo de forward em CPU e micro-overfit |

## Presets (vocab 8192 da #17, exceto `tiny`)

| preset | d_model | camadas | cabeças (kv) | parâmetros |
|---|---|---|---|---|
| tiny | 64 | 2 | 4 (4) | 119.296 (vocab 259, testes) |
| s5m | 256 | 6 | 4 (4) | 6.950.144 |
| m15m | 384 | 8 | 6 (6) | 17.504.640 |
| l30m | 512 | 8 | 8 (4, GQA) | 27.533.824 |

## Contrato com a #17 e a #19

- Tokenizer: `vocab_size`, `encode(str)->list[int]`, `decode(list[int])->str`, `pad_id=0`, `bos_id=1`, `eos_id=2`; bytes crus em 3..258; `encode` não põe BOS/EOS. O modelo só lê `vocab_size`.
- `CausalLM(cfg).forward(idx[B,T], targets=None) -> (logits[B,T,V], loss|None)`. `targets` já deslocado (`shift_targets`); padding vira `-100` e é ignorado na loss. `T > max_seq_len` levanta `ValueError`.
- Loss é cross-entropy média em nats por token; BPB (#19) = loss_total_nats / (ln 2 · bytes_do_texto).

## Como rodar

```
# CI (sem torch): os testes torch pulam
PYTHONPATH=experiments/06-transformer python -m unittest discover -s experiments/06-transformer/tests/model -v
# local com torch (testado com torch 2.15.0 CPU, Python 3.11)
PYTHONPATH=experiments/06-transformer python -m model.smoke
```

## Limitações

- CI não tem torch: lá só rodam config, referência NumPy (causalidade, shapes, contagem, loss) e tokenizer fixture. Paridade torch↔NumPy, gradientes, gradcheck e micro-overfit rodam só localmente; o log vai no PR.
- Sem KV-cache em `generate` (recalcula o contexto inteiro); suficiente para avaliação pequena.
- Nenhum treino real aqui: o pré-treino com orçamento é da #19.
