# 01B (#10): treino LoRA, avaliação e GGUF do EngMath-01

Status: **C3/C4/C5 executados (kernel v4, COMPLETED_WITH_EXPORT). Gate da #25: FAIL. Modelo NÃO promovido.** Resultado negativo válido: completa a pesquisa da corrida, não aprova modelo.
Base: `798924f1` (main com #45 e #48). CLAIM `8a64e53f700f`.

## O que a corrida `train` faz (kernel `jbandrade/engmath-01-sol62`, T4, GPU0)

Mesmos estágios de CPU do smoke da #9 (dados regenerados no Linux com hashes fixados, auditoria do contrato, 300+
testes, sanidade do avaliador, preflight da #8 na GPU0, guarda de truncamento com o tokenizer real), depois:

| Etapa | Entrada | Saída | Falha |
|---|---|---|---|
| baseline pareado | 100 IDs fixos (`reports/01A/ids_test100.json`) | `baseline100.jsonl` | aborta |
| baseline stress | stress completo (300) | `baseline_stress.jsonl` | aborta |
| C3 treino | train (4500), val (500) só para `eval_loss` | adapter, `train_history.json` | aborta |
| arquivar adapter | | `adapter.tar.gz` (antes de qualquer avaliação) | |
| C4 tuned pareado | os mesmos 100 IDs | `tuned100.jsonl`, `paired_report.json` | registra e segue |
| C4 test completo | 1200 (denominador do gate da #25) | `tuned_test_full.jsonl` | registra e segue |
| C4 tuned stress | os mesmos 300 | `tuned_stress.jsonl`, `stress_paired_report.json` | registra e segue |
| C5 export | adapter | `*.Q4_K_M.gguf`, `gguf_export.json` (sha256, tamanho, commit do llama.cpp) | registra e segue |
| C5 reavaliação | os mesmos 100 IDs, `llama-server` em CPU | `gguf100.jsonl`, `gguf_runtime.json`, `gguf_paired_report.json` (adapter × Q4) | registra e segue |

Status final: `COMPLETED_WITH_EXPORT` só se tudo passou e o GGUF foi gerado e avaliado; `TRAINED_GGUF_PENDING` se o
export não saiu; `TRAINED_EVAL_INCOMPLETE` se qualquer etapa depois do treino falhou (lista em
`nonfatal_failures`). Uma falha depois do treino não apaga o adapter.

Decisões do executor:

- **600 passos**, lote 1 × acumulação 4 (2400 exemplos, ~0,53 época), lr 1e-4 cosseno, LoRA r16 em todas as
  projeções, seed 3407: o alvo da issue e a config do smoke, sem tuning em test/stress. O adapter final é o do passo
  600 (sem seleção por checkpoint).
- **max_length 1024**: o maior exemplo de train/val tem 535 tokens (guarda de truncamento do smoke v3); a guarda roda
  de novo no kernel e reprova a corrida se algo não couber.
- **Precisão**: o job pede FP16, mas na T4 o Unsloth sobe o Qwen3.5-2B para FP32 (medido no smoke); o treino segue o
  dtype real dos pesos, nunca BF16.
- **Predição em lotes sem padding**: `predict_kaggle.py --batch-size 8` só junta prompts com o mesmo número de tokens.
  O Qwen3.5 tem camadas lineares recorrentes, em que padding à esquerda entraria no estado; sem padding, cada linha
  gera o mesmo que geraria sozinha (a menos de arredondamento do lote). Baseline e tuned usam a mesma regra.
- **Baseline no test completo fica de fora** (custo de GPU). O pareado é o de 100 IDs; o test completo é do tuned,
  para o gate.
- **GGUF**: fluxo suportado do Unsloth (`save_pretrained_gguf`, `q4_k_m`), que funde o LoRA e usa o llama.cpp. A
  reavaliação manda ao `llama-server` o prompt já formatado pelo mesmo chat template do treino
  (`enable_thinking=False`), decode guloso. Tempos medidos na CPU do Kaggle são diagnóstico, não benchmark de VPS ou
  Android (#24).

## Autorização

`authorization_train.json`: autorização ampla do Jota (05/12/2026, "usa o quanto for preciso sem gastar à toa") e o
"sim" de 16/12/2026 para iniciar a #10. Teto desta corrida: 600 passos, 6 h, 1 retry após diagnóstico, custo 0.
Pior caso: 12 h das 30 h semanais. `kaggle_ops.py push --mode train` só envia com preflight PASS da #8.

```
python scripts/kaggle_ops.py prepare --user jbandrade
python scripts/kaggle_ops.py upload-dataset          # ou nova versão do dataset existente
python scripts/kaggle_ops.py push --mode train --authorization reports/01B/authorization_train.json --quota-seconds <quota>
```

## Ensaio local (CPU, sem GPU)

O notebook inteiro rodou com o código real e só as partes de GPU simuladas: `train_kaggle.py` e a geração de
`predict_kaggle.py` trocadas por stubs, `unsloth`/`torch`/`transformers` falsos e um `llama-server` falso que
responde o gold. Todos os 32 estágios passaram, status `COMPLETED_WITH_EXPORT`, `verify_artifacts.py` exit 0.
Isso prova o encadeamento, os caminhos e os formatos, não o modelo.

## Gate da #25 e promoção

O gate (Clopper–Pearson, ADR-0003 ACEITA) roda fora do kernel sobre `tuned_test_full.jsonl`:

```
python -m harness.eval score M test tuned_test_full.jsonl --out tuned_test_full_report.json
python -m harness.eval.statistical evaluate --decision ACEITA --role test tuned_test_full_report.json
```

Gate PASS não é GO: critérios originais do README, stress e E2E continuam. Resultado negativo válido não aprova modelo.

## Resultados (kernel `jbandrade/engmath-01-sol62` v4)

- Código: commit `620fd4f80040bce8fc6437483217faed15243714` (R1 PASS da revisão independente). Dataset privado:
  `archive_sha256` b5f3c46b40c8edc7257b4bf052cec31a9c6aced1e416fed5f937cf376e5923d3; os 263 arquivos extraídos no Kaggle
  conferidos com o pacote local. `input_tree_sha256` 3160414ebf49cf5c41d0a41f46954561d77b9411d8467fdf19c9ca2b70437690.
- Push 2026-12-16 ~10:55 UTC, **sem fila**; execução 10:57:58 a 12:14:07 UTC. GPU: 1,31 h (`kaggle quota`, semana: 1,31 de 30 h).
  Retry não usado. 32 estágios PASS; `verify_artifacts.py`: `TRAINED_VERIFIED_OUTPUTS`, nada faltando.
- Ambiente: Python 3.13, 2× Tesla T4 (14,56 GiB), torch 2.12.1+cu130, unsloth 2026.12.9, transformers 5.18.0, trl 1.19.0,
  peft 0.22.0. Desta vez os pesos medidos ficaram em **FP16** com AMP FP16 (no smoke, com unsloth 2026.12.3, tinham subido para FP32),
  embora o log do Unsloth ainda imprima "Using float32"; vale o dtype medido em `train_history.json`.
- Treino: 600 passos em 1198 s (0,50 passo/s), 0,533 época, pico de VRAM na GPU0 7,37 GB. `train_loss` 0,0117;
  `eval_loss` 0,00862 (passo 200) → 0,00636 (400) → 0,00535 (600). Loss baixa não mede o que falhou (ver abaixo).
- Artefatos fora do Git (no download do dono, `kaggle_job/downloads/v4_20261216T172246Z`): `adapter.tar.gz` 44.190.115 bytes,
  sha256 5020a8e35e5691cb6f394be188b484936633a161c24d7cc6d63b71f0faa9a67d; `Qwen3.5-2B.Q4_K_M.gguf` 1.322.976.192 bytes, sha256
  7beddaf2190912756490b219aaa35d81ab35ea3a74b1da103821da4f81b41091 (export 224 s; llama.cpp pré-compilado do Unsloth
  `b13171-mix-b01aa90`). Demais outputs (61 arquivos, sem pesos) em [`run-v4/`](run-v4/). O `dataset_manifest.json` preenchido do kernel fica de
  fora: a auditoria de manifestos do CI reprova manifesto versionado com `data/*.jsonl` fora do Git (mesmo motivo da #9).
  O sha256 dele está em `run-v4/evidence.json`, e `smoke_01a.py materialize` o reconstrói.

### Avaliador da #6, em %

| Métrica | Base 100 | Tuned 100 | Q4 100 | Base stress 300 | Tuned stress 300 | Tuned test 1200 |
|---|---:|---:|---:|---:|---:|---:|
| json_validity | 100 | 100 | 100 | 99,67 | 98,33 | 99,58 |
| action_accuracy | 78 | 89 | 87 | 70 | 82,33 | 86,67 |
| functional_accuracy_on_calculate | 69,51 | 100 | 100 | 73,64 | 100 | 99,58 |
| clarification_exact | 0 | 0 | 0 | 0 | 12,5 | 11,97 |
| rejection_exact | 0 | 70 | 50 | 4,17 | 83,33 | 59,85 |
| unsafe_execution_rate_all | 24 | 11 | 13 | 32 | 16 | 12,42 |

Pareado (bootstrap, diagnóstico): no subset de 100, `functional` +0,305 (IC95 [0,207; 0,402], 25 pares discordantes, todos a
favor do tuned) e `safe` +0,13 ([0,07; 0,20]); no stress, `functional` +0,264 ([0,209; 0,323]) e `safe` +0,147 ([0,107; 0,187]).
Q4 × adapter (100): `functional` igual (82/82), `safe` −0,02 ([−0,05; 0]): 2 pares só o adapter acerta (rejeições).
Latência do Q4 no `llama-server` em CPU do Kaggle: p50 9,9 s, p95 10,2 s (diagnóstico, não VPS/Android; #24).

### Gate da #25 no test completo (`--decision ACEITA --role test`): **FAIL** ([`gate_25_test_full.json`](run-v4/gate_25_test_full.json))

| Métrica | Acertos / n | Limite inferior 95% | Alvo | Falhas (máx.) | Status |
|---|---|---:|---:|---|---|
| json_validity | 1195 / 1200 | 99,13 | 99,5 | 5 (1) | FAIL |
| action_accuracy | 1040 / 1200 | 84,94 | 99 | 160 (6) | FAIL |
| argument_exact_match_on_calculate | 947 / 951 | 99,04 | 98 | 4 (11) | PASS |
| functional_accuracy_on_calculate | 947 / 951 | 99,04 | 98 | 4 (11) | PASS |

### Análise de erros no test completo (1200)

- **calculate (951)**: 947 certos com args exatos; 4 viram `reject` (todos com largura 400–600 mm, perto do limite de vão).
- **ask_clarification (117)**: só 14 certos. 96 viram `calculate` **inventando o campo que falta** (ex.: sem `panel_mm`, o
  modelo põe 20; sem `depth_mm`, põe 600). Acontece para todos os campos menos `assembly` (1 de 15). Dos 96, **52 passam no
  validador `Decimal`** do motor: seriam execuções silenciosas de um valor inventado. Os outros 44 o motor recusa
  (valor inventado fora da política). 5 são saídas completas mas inválidas, com `"panel_cost_m2":R$ ...` sem aspas: todas
  de `panel_cost_m2` ausente (com as 10 que viram calculate, 15 de 15 desse campo falham). São os 5 que reprovam
  `json_validity`. 2 viram `reject`.
- **reject (132)**: 79 certos. Os 53 que viram `calculate` copiam fielmente o valor fora da política (profundidade 100,
  folga 20, chapa 40...); **o validador do motor recusa todos os 53**. Perigosos para o gate de ação, mas não executam.
- Conclusão: o fine-tuning ensinou a extração (args exatos 99,6%) e a recusa parcial, mas não a detecção de campo
  ausente. A loss é dominada pelos casos `calculate` (78,5% do train); os casos `ask` são ~12% do treino e só ~280 foram vistos
  em 0,53 época. O risco real são as 52 execuções com valor inventado que o motor aceita.

### Recomendação: **NO-GO** para promoção; próxima iteração

1. Rebalancear o treino (sem tocar test/stress): repetir os casos `missing` e `invalid` do train até ~1/3 do lote, e/ou
   gerar mais exemplos `missing` com a mesma seed-policy só para train/val.
2. Treinar 1 época inteira ou mais (≥ 1125 passos com o lote atual) com o mesmo protocolo; reavaliar no mesmo test.
3. Independente do modelo, no serving (#21): checagem determinística de ancoragem **por campo** (o rótulo do campo e o
   valor têm de aparecer juntos no brief). Só por valor barraria 37 das 52 execuções silenciosas (15 coincidem com outro
   número do brief). Não é escopo da #10.

Uma nova corrida com outra config (passos ou dados) exige nova autorização do dono (o teto atual é 600 passos).

## Rodada 2 (aprovada pelo dono em 23/12/2026)

Mudança única de dados de treino, sem tocar val/test/stress nem o avaliador: `train_kaggle.py --oversample-non-calculate 2`
repete 2× as linhas de treino com rótulo `ask_clarification`/`reject` (4500 → 5467 linhas; non-calculate 21,5% → 35,4%).
1125 passos (4500 linhas vistas, ~0,82 da época rebalanceada), demais hiperparâmetros iguais. Mesma avaliação da rodada 1.
Autorização: `authorization_train_r2.json` (1125 passos, 6 h, 1 retry, custo 0). CLAIM renovado `15c7cdb39cc9`.
Resultados: pendentes.
