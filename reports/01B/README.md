# 01B (#10): treino LoRA, avaliação e GGUF do EngMath-01

Status: **código pronto e ensaiado em CPU; corrida GPU ainda não executada.** Nenhuma métrica de modelo aqui ainda.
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

## Resultados

Pendente da corrida GPU.
