# 06C (#19): relatórios do pré-treino em CPU

Primeira rodada: só CPU do container de nuvem (4 vCPU Xeon 2,3 GHz, Python 3.11.18, torch 2.16.0 do PyPI,
NumPy 2.2.6), custo 0, sem GPU. Autorização: [`authorization_cpu.json`](authorization_cpu.json)
(`gpu_authorized: false`, `max_cost: 0`). Código em [`../train/`](../train/README.md).

## Arquivos

| arquivo | o que é |
|---|---|
| `06c_profile_cpu.json` | tokens/s e pico de RSS por preset (entrada aleatória, B=8, T=256) |
| `06c_cpu-s5m-a.json`, `_log.jsonl`, `_stdout.txt` | passos 0→1000 (commit `1127180`) |
| `06c_cpu-s5m-b.json`, `_log.jsonl`, `_stdout.txt` | **retomada** do checkpoint 1000 → 2000, mesmo pedido, consumo acumulado; avaliação val + test |
| `06c_cpu-s5m-final-eval.json` | só avaliação do checkpoint 2000 (commit `18a8025`): grade do bigrama ampliada para `k` não ficar na borda e janelas de avaliação sem a posição extra; números do modelo idênticos aos do `b` |

Os checkpoints (`engmath-checkpoint/1` + blobs, 160 MB) não estão no Git; os hashes estão em `checkpoints` de
cada relatório (`state_sha256`, `model_blob_sha256`). Passo 2000: estado `1e273c13…`, pesos `7a231bd8…`.

## Comandos reais

```bash
A="--preset s5m --seq-len 256 --batch-size 16 --total-steps 2000 --warmup 100 --lr 1e-3 --seconds 7200 \
   --authorization experiments/06-transformer/reports/authorization_cpu.json --ckpt-dir /tmp/06c-ckpt"
python experiments/06-transformer/train/throughput.py --presets s5m m15m l30m --out experiments/06-transformer/reports/06c_profile_cpu.json
python experiments/06-transformer/train/pretrain.py $A --stop-at 1000 --run-id cpu-s5m-a --checkpoint-every 250 --eval-every 250 --eval-docs 40
python experiments/06-transformer/train/pretrain.py $A --run-id cpu-s5m-b --checkpoint-every 250 --eval-every 250 --eval-docs 40 --with-test
python experiments/06-transformer/train/pretrain.py $A --run-id cpu-s5m-final-eval --with-test   # alvo já atingido: só avalia
```

## Perfil por preset (CPU, passo completo forward+backward+AdamW, B=8, T=256, 4 threads)

| preset | parâmetros | tokens/s (mediana) | pico RSS | pesos+grad+AdamW (exato) |
|---|---|---|---|---|
| s5m | 6.950.144 | 8.227 | 1.431 MiB | 106 MiB |
| m15m | 17.504.640 | 3.784 | 1.931 MiB | 267 MiB |
| l30m | 27.533.824 | 2.493 | 2.411 MiB | 420 MiB |

VRAM não medida (sem GPU nesta rodada). O RSS inclui o runtime do torch (~1 GiB).

## Corrida s5m

- Dados: train de `ptbr-machado` + `technical-synth-ptbr` (1.938.741 tokens no fluxo, com EOS); 2000 passos ×
  4096 tokens = 8,19 M tokens ≈ **4,2 épocas**. Cobertura do vocabulário no train: 7900/8192 ids (96,4 %);
  tokens de val sem ocorrência no train: geral 0,006 %, técnico 5,7 %.
- Orçamento: pedido `compute_job/1` de 2000 passos, 8.192.000 tokens, 7200 s; consumo acumulado final
  2000 passos, 8.192.000 tokens, **1072 s** de treino, 0 retry, custo 0. Throughput real 7,5–7,8 k tokens/s
  (inclui checkpoint a cada 250 passos).
- Retomada: a invocação `b` partiu do checkpoint 1000 da `a` (`resumed_from: 1000`) e o runner seguiu o
  consumo acumulado; cada bloco de 250 passos também retomou do checkpoint anterior. A igualdade bit a bit
  contínuo × retomado é provada nos testes (`train/tests/test_train_torch.py`), não nesta corrida.
- Loss de treino (média de 100 passos): 6,90 → 4,88 (passo 251) → 4,29 (901) → 3,87 (1901).

### BPB no mesmo texto (passo 2000; IC 95 % bootstrap sobre documentos)

| split | docs | bytes | modelo s5m | bigrama (k=100) | unigrama | uniforme | modelo − bigrama [IC] |
|---|---|---|---|---|---|---|---|
| general/val | 430 | 768.848 | **1,733** | 1,898 | 2,554 | 3,309 | −0,166 [−0,168; −0,163], melhor em 430/430 |
| general/test | 602 | 1.062.707 | **1,763** | 1,930 | 2,591 | 3,344 | −0,167 [−0,170; −0,164], melhor em 602/602 |
| technical/val | 180 | 64.697 | 4,933 | **4,806** | 5,446 | 7,362 | +0,127 [+0,090; +0,164], melhor em 60/180 |
| technical/test | 180 | 107.262 | 5,340 | **5,188** | 5,734 | 7,287 | +0,152 [+0,126; +0,179], melhor em 4/180 |

`k` do bigrama escolhido em val entre 1 e 3000 (ótimo interior em 100). `test` só foi lido para o relatório
final e não participou de nenhuma escolha.

### Leitura

- **Geral (Machado):** o transformer s5m supera com folga todos os baselines triviais, em val e no holdout,
  em todos os documentos. Ainda assim 1,73 BPB é alto em termos absolutos e o modelo não gera texto fluente.
- **Técnico (sintético): resultado negativo.** O modelo fica **pior que o bigrama** em val e test, e o BPB de
  val técnico **subiu** durante o treino (subconjunto de 40 docs: 3,67 no passo 250 → 4,33 no 1750) enquanto
  o geral caía. Val/test técnicos usam famílias de modelo de texto não vistas no treino; o modelo decorou as
  famílias do train (tokens de val técnico sem ocorrência no train: 5,7 %) em vez de generalizar formato.
- Há sobreajuste geral também: depois de ~4 épocas a perda de treino (3,87 nats, mistura dos dois corpora)
  está bem abaixo da de val geral (4,72 nats).

## Limitações

- Uma semente, um preset (s5m), uma configuração de hiperparâmetros, sem busca; m15m/l30m só no perfil.
- Corpus pequeno (≈ 1,9 M tokens) e de um único autor do século XIX; BPB aqui não mede qualidade em PT-BR atual
  nem em texto técnico real. Comparar com Qwen ou outros modelos **não** implica paridade de capacidade: os BPB
  só são comparáveis no mesmo texto, e nenhum modelo externo foi avaliado aqui.
- Avaliação em janelas não sobrepostas de 256 tokens (sem contexto entre janelas): BPB do modelo um pouco
  pessimista em documentos longos; os baselines não usam contexto além de 1 token.
- O BOS nunca aparece no fluxo de treino (`ids + [eos]`), mas a avaliação começa cada documento com `[bos]`.
  A revisão R1 mediu o efeito trocando o contexto inicial por EOS: general val/test 1,733/1,763 → 1,727/1,757,
  técnico praticamente igual (4,933 → 4,933; 5,340 → 5,345); as conclusões não mudam. Na próxima rodada, pôr
  BOS no fluxo ou avaliar a partir de EOS.
- IC por bootstrap são diagnósticos, não gate estatístico.
- Tempo de CPU medido num container compartilhado; tokens/s pode variar entre execuções.
- Sem GPU: VRAM, tokens/s em T4 e um treino maior ficam para uma rodada com autorização própria.

## Próxima hipótese (fora desta rodada)

SFT técnico só depois de uma base que generalize no corpus técnico; antes disso, testar regularização
(dropout, menos épocas/early stopping por val) ou mais texto técnico variado no pré-treino.
