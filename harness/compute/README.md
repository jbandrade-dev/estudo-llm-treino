# harness/compute — I01 (#8): preflight de compute e checkpoint retomável

CPU-first, somente stdlib, **dry-run**: nada aqui lança job remoto, usa GPU além de medir memória da GPU0,
lê valor de credencial, chama rede ou gasta. Os scripts existentes do 01 (`train_kaggle.py`,
`scripts/kaggle_ops.py`, notebooks) não foram alterados. Formatos `compute_job/1`, `compute_preflight/1`,
`compute_smoke/1` e `engmath-checkpoint/1` são **provisórios** deste módulo; a autorização usa o bloco
`authorization` do RunManifest v1 (H01), sem mudar o schema.

## Comandos

```
python -m harness.compute check-budget --job job.json --authorization auth.json
python -m harness.compute preflight    --job job.json --authorization auth.json [--workdir DIR] [--quota-seconds N] [--format json]
python -m harness.compute smoke        [--steps 12 --resume-at 5 --seed 0 --rtol 1e-12 --atol 0] [--out smoke.json]
python -m harness.compute verify-hf-checkpoint /kaggle/working/train_logs/checkpoint-200
```

`--authorization` aceita o bloco puro ou um RunManifest v1 inteiro. Sem ele, o job é recusado.
Saída: `0` PASS/ALLOW · `1` REFUSED/FAIL · `2` uso (argparse) · `3` BLOCKED.

Exemplo de pedido (`compute_job/1`):

```json
{"schema_version": "compute_job/1", "device": "kaggle", "mode": "smoke", "steps": 20, "tokens": 40000,
 "seconds": 1800, "retries": 1, "dtype": "fp16", "estimated_vram_bytes": 12000000000,
 "checkpoint_bytes": 200000000, "checkpoints_kept": 2}
```

`measured_tokens_per_second` é opcional e só deve vir de medição real (sem previsão fictícia).

## Política aplicada (Compute Budget / ADR-0004)

| Regra | Código |
|---|---|
| Sem autorização, `source` vazio/genérico, campo ausente ou de tipo errado | `E_NO_AUTHORIZATION`, `E_AUTH_FIELD` |
| Pedido acima de `max_steps/max_tokens/max_seconds/max_retries` | `E_OVER_BUDGET` |
| Job `cuda`/`kaggle` sem `gpu_authorized: true` | `E_GPU_NOT_AUTHORIZED` |
| Smoke CPU > 900 s; smoke GPU > 1800 s ou > 30 passos (mesmo se autorizado acima) | `E_SMOKE_CEILING` |
| `max_retries > 1` | `E_RETRY_CEILING` |
| `max_cost > 0` (qualquer valor, inclusive `1E-19`) | `E_PAID_COST` |
| Estimativa medida (tokens / tokens·s⁻¹) acima do tempo pedido | `E_TIME_ESTIMATE` |
| VRAM estimada > livre; BF16 sem suporte confirmado (T4 = FP16); disco < checkpoints×(mantidos+1)+512 MiB; tempo > quota Kaggle | `E_VRAM_INSUFFICIENT`, `E_DTYPE_UNSUPPORTED`, `E_DISK_INSUFFICIENT`, `E_QUOTA_EXCEEDED` → REFUSED |
| Credencial Kaggle ausente; quota desconhecida; torch/CUDA ausente; ambiente CPU-only; VRAM/disco não medidos | `E_CREDENTIAL_MISSING`, `E_QUOTA_UNKNOWN`, `E_TORCH_MISSING`, `E_DEVICE_UNAVAILABLE`, `E_DEVICE_DISABLED`, `E_VRAM_UNKNOWN`, `E_DISK_UNKNOWN` → BLOCKED |

REFUSED prevalece sobre BLOCKED e todos os erros são listados. Os tetos podem ser reduzidos pela
autorização, nunca ampliados neste MVP. Só um preflight PASS devolve `run_manifest_fragments`
(`environment`, `hardware`, `authorization`) para o RunManifest.

**Kaggle.** O adaptador só verifica *presença* de credencial (`KAGGLE_API_TOKEN`, par
`KAGGLE_USERNAME`+`KAGGLE_KEY`, `KAGGLE_CONFIG_DIR`, `~/.kaggle/…`, `~/.config/kaggle/…`) e relata o nome
da fonte, nunca valor nem caminho. A quota restante é informada pelo operador (`--quota-seconds`). VRAM e
disco do kernel são nominais no dry-run (avisos `W_VRAM_NOMINAL`/`W_DISK_UNVERIFIED`): dentro do kernel,
rodar o preflight `cuda` antes de treinar. `execute()` de todo adaptador levanta `DryRunOnly`.

## Checkpoint e resume

`checkpoint.save_checkpoint` exige `step, model, optimizer, scheduler, rng, cursor`, grava JSON canônico
(floats exatos, sem NaN/Infinity) + blobs, com sha256 por arquivo em `MANIFEST.json`, em diretório temporário
renomeado atomicamente. Checkpoint é imutável; o último com hash/arquivos/passo divergentes levanta
`E_CKPT_CORRUPT` (sem voltar silenciosamente a um anterior); `.tmp-*` e diretórios sem MANIFEST são ignorados.

`runner.run` aplica os limites ao consumo **acumulado** da corrida: o checkpoint guarda `x-runner`
(passos, tokens, segundos e retries já gastos), e retomar com a mesma autorização não renova o orçamento.
Continuar exige autorização com limites maiores. O runner para **antes** de exceder `max_steps`, `max_tokens`
ou `max_seconds` e grava checkpoint (`run_state` `BLOCKED`). A previsão de tokens do próximo passo é o
maior valor entre o previsto e o maior passo já observado. O tempo é checado entre passos, com margem de
1,25× o passo mais lento. Se, ainda assim, um passo real ultrapassar um limite (passo maior que todos os
anteriores ou passo lento), o resultado é `FAILED` com `budget_exceeded: true`, nunca um `BLOCKED` limpo.
O estado, que é consistente, fica salvo. Retry: no máximo 1 por corrida (acumulado) e só com diagnóstico
não vazio; volta ao último checkpoint e os passos refeitos contam no orçamento. Quando o passo falha, o
estado parcial em memória não é salvo. O timeout rígido de um passo travado é do processo externo
(`timeout` no CI, timeout do kernel Kaggle).

`smoke` compara N passos contínuos com uma sessão interrompida em k + retomada (tolerância `rtol/atol`) e
prova que o teste enxerga cada componente: descartar optimizer, scheduler, RNG, cursor ou modelo no resume
**tem** de divergir. O treinador é sintético (regressão linear, SGD+momentum, warmup+cosseno), não é modelo
do projeto nem produz métrica científica.

`verify-hf-checkpoint` confere um `checkpoint-N` do HF Trainer (o que `train_kaggle.py` grava com
`save_strategy="steps"`): `optimizer.pt`, `scheduler.pt`, `rng_state*.pth`, `trainer_state.json`
(`global_step` = N) e pesos (`adapter_model.*`/`model.*`), com sha256 de cada arquivo.

## Limitações

- Resume exato provado no treinador sintético em CPU; resume do Trainer HF/Unsloth em GPU real ainda não
  foi executado (exige autorização de GPU, fora desta issue).
- Timeout suave é cooperativo; não interrompe um passo travado.
- Quota Kaggle depende de informação do operador; não há leitura automática.
- A contabilidade acumulada vive no `ckpt_dir`. Apagar o diretório ou usar outro zera o consumo. O
  vínculo entre corrida e autorização (por exemplo, referência da autorização no checkpoint) fica como
  follow-up.
- Um passo que ultrapassa o limite já consumiu o recurso. O runner registra a violação, não a impede.
