# Contrato de aceitação 06B (issue #18): transformer causal próprio 5–30M

> Contrato de aceitação escrito por sessão independente do executor, antes da implementação (base `798924f`). Os testes ao lado são a forma executável deste contrato e não devem ser editados pelo executor: mudança de contrato se pede à sessão de testes ou ao proprietário. Passar nos testes não aprova modelo, não autoriza fabricação nem merge.

Teste: `experiments/06-transformer/tests/model/test_acceptance_06b.py` (30 testes: 18 sem torch, que rodam no CI; 12 com torch, pulados no CI e obrigatórios na evidência local do PR).

## Interface (pacote `model` em `experiments/06-transformer/`)
- `model.config`: dataclass `GPTConfig` (`vocab_size, d_model, n_layer, n_head, n_kv_head, d_ff, max_seq_len, dropout, pos, tie_embeddings, norm_eps`), `PRESETS` com `tiny`, `s5m`, `m15m`, `l30m`, e `count_params(cfg) -> int` em Python puro.
- `model.numpy_ref`: `init_params_numpy(cfg, seed)` (dict nome -> ndarray float64, chaves do state_dict), `forward_numpy(params, cfg, idx) -> logits [B, T, V]`, `cross_entropy_numpy(logits, targets, ignore_index=-100)`.
- `model.data_utils`: `shift_targets(ids) -> (ids[:, :-1], ids[:, 1:])`, `ByteTokenizer` (259 ids, 3 especiais).
- `model.gpt.CausalLM(cfg).forward(idx, targets=None) -> (logits, loss | None)`, `num_params()`, `generate(idx, max_new_tokens, temperature=0.0)`; `model.bigram.BigramLM(vocab_size)` com a mesma assinatura.
- `model.config`, `model.numpy_ref` e `model.data_utils` não importam torch.

## Gates
1. Parâmetros: `5e6 <= count_params <= 30e6` para `s5m`, `m15m`, `l30m`, crescentes e distintos; `tiny < 1e6`; `count_params` igual à soma dos tamanhos dos arrays NumPy e aos parâmetros únicos do torch; cresce com profundidade e largura; pesos amarrados contam uma vez.
2. Shapes: logits `[B, T, V]` finitos para `T` de 1 a `max_seq_len`; `T > max_seq_len` levanta `ValueError`.
3. Causalidade: alterar tokens em posições `> t` não muda logits em `<= t` (tolerância 1e-9 em float64) e muda os de `> t`; prefixo dá os mesmos logits; no torch, gradiente da saída em `<= t` em relação aos embeddings de `> t` é exatamente zero. Vale para `pos` learned e rope, GQA e pesos não amarrados.
4. O passado é usado: alterar um token anterior muda o logit da última posição.
5. Perda t+1 independente: `loss` igual ao oráculo do teste (log-softmax próprio, média, `ignore_index`), a 1e-8 no torch e 1e-10 no NumPy; rótulo sem deslocamento é detectado.
6. Paridade torch x NumPy: `atol 1e-5` com `load_state_dict(strict=True)`.
7. Gradiente: todo parâmetro recebe gradiente finito e não nulo.
8. Perda inicial a no máximo 0,5 de `ln(V)`.
9. Micro-overfit CPU: vocab 64, 1 x 32 tokens fixos, AdamW do próprio teste, 300 passos, perda final < 0,1, argmax igual ao alvo, em menos de 120 s. Nenhum treino longo.
10. Baseline bigram: logits em `t` dependem só de `idx[t]`; perda confere com o oráculo.
11. Determinismo por seed; `eval` sem dropout.
