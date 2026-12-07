# 01A (#9): auditoria, baseline e smoke do EngMath-01

Status: **C0 local PASS; C2 smoke GPU pendente de execução** (esta seção é atualizada com o resultado real do
kernel). Smoke não é treino validado nem benchmark. Base: `a34f827e` (main com #43 e #44). CLAIM `756521060744`.

## C0: auditoria local (CPU)

| Verificação | Comando | Resultado |
|---|---|---|
| Gerar dados | `python -m engmath.generate --out data --seed 3407` | 4500 / 500 / 1200 / 300 |
| Manifesto v1 (#5) com hashes fixados | `python scripts/smoke_01a.py materialize --template reports/01A/dataset_manifest.template.json --pins reports/01A/expected_splits.json --out M` | PASS |
| Auditoria do contrato de dados | `python -m harness.data audit M --base-dir .` | OK, 0 vazamento (id, texto exato, normalizado, quase-duplicata MinHash completa) → `harness_data_audit.json` |
| Auditoria legada | `python scripts/audit_dataset.py --out reports/01A/audit_dataset_local.json` | PASS; gold `calculate` válido no motor `Decimal` em todos os splits |
| Sanidade do avaliador (#6) no test real, n=100 | `python scripts/smoke_01a.py sanity --manifest M --base-dir .` | PASS, 11 casos negativos → `scorer_sanity.json` |
| Testes | `python -m unittest discover -s tests` (Python 3.11) | 293 OK |

Hashes SHA-256 dos splits (bytes LF): `expected_splits.json`. São iguais aos de `docs/data_audit_local.json`.
O gerador grava em modo texto, então no Windows sai CRLF e o hash não bate; o `materialize` reprova essa cópia em
vez de reescrever o hash. O kernel regenera os dados no Linux.

Casos negativos provados em `scorer_sanity.json`: gold como predição dá 100%; JSON cortado dá 0% de validade;
predição ausente conta como falha; predição duplicada invalida a execução; dimensão errada não é exata; `1930` contra
`1930.0` não é exato; `calculate` sobre entrada que pede esclarecimento conta como execução insegura; o pareamento
recusa IDs deslocados e predição sem registro de truncamento.

## Baseline pareado

- IDs fixos: `ids_test10.json` (smoke) e `ids_test100.json` (para a #10), primeiros N do split `test` na ordem do
  arquivo, lidos pelo contrato #5 com hash conferido. O de 10 é prefixo do de 100.
- `predict_kaggle.py --ids` usa exatamente essa lista, nessa ordem, para baseline e tuned; id ausente é erro.
- Cada predição registra `generated_tokens` e `hit_max_new_tokens`. `smoke_01a.py pair` reprova IDs divergentes,
  ordem diferente, falta do registro e **qualquer completion truncada** em baseline ou tuned (revisão R1/B1: antes,
  10 de 10 cortadas passavam com 100%). Truncadas ficam listadas em `truncated_completions`.
- Comparação pareada com bootstrap (`harness.eval.paired`) é diagnóstico; n=10 não é evidência de ganho (#25).

## Autorização e portão de GPU (#8)

- `authorization_smoke.json`: autorização do Jota em 05/12/2026 ("usa o quanto for preciso sem gastar à toa; temos
  30h semanais"), registrada com o teto de smoke do Compute Budget: 30 passos, 1800 s, 1 retry, custo 0. Não cobre a #10.
- `scripts/kaggle_ops.py push` agora exige `--authorization` e `--quota-seconds` e só envia o kernel com preflight
  `PASS` da #8 (credencial presente, quota, orçamento). O portão roda antes de gravar o notebook, e o `--timeout`
  enviado ao Kaggle é o mesmo `seconds` que o portão validou. `--quota-seconds` é lido à mão de `kaggle quota`
  pelo operador (o adaptador da #8 não consulta a quota). `compute_job_smoke_t4.json` + `check_budget_smoke.json`: ALLOW.
- Dentro do kernel, antes do treino: preflight `cuda` mede VRAM/BF16/disco da GPU0 contra a mesma autorização, e a
  guarda `truncation` da #6 roda com o tokenizer real sobre todo o treino e a validação.

## C2: smoke GPU

Comando (no PC do dono, onde está a credencial; clonar com `core.autocrlf=false` no Windows):

```
python scripts/kaggle_ops.py prepare --user jbandrade
python scripts/kaggle_ops.py upload-dataset
python scripts/kaggle_ops.py push --mode smoke --steps 20 --authorization reports/01A/authorization_smoke.json --quota-seconds <quota>
```

### Tentativa 1: ERROR antes do treino (diagnóstico registrado)

- Kernel `jbandrade/engmath-01-sol62` versão 1, commit `7a3ddfdf0cba87e787b8aeb1907419612a27ea6d`, T4 ×2, privado.
  Push 2026-12-05 15:19 UTC, 6 h 50 min na fila, execução 22:08:10 a 22:09:56 UTC (107 s). GPU gasta: 0,07 h.
- Passaram: `nvidia_smi`, `generate_data`, `materialize_manifest` (hashes iguais aos fixados), `data_contract_audit`.
- Falhou: `unittest`, com 301 testes e 2 falhas (`science.test_e2e_smoke.CliOnFixtureManifestTests.test_paired_cli` e
  `test_score_fixture_test_split`: `E_MISSING_FILE em train`). Nada de treino, baseline ou tuned rodou. Nenhuma métrica.
- Causa raiz: o pacote enviado ao Kaggle não tem `.git`, e `harness.data.contract.discover_root` usa `.git` para achar a
  raiz do repositório. Sem ele, os caminhos da fixture foram resolvidos a partir da pasta do manifesto. Reproduzido
  localmente extraindo o ZIP de `prepare` (2 falhas). Com `git init` na raiz extraída, os 301 testes passam.
- Correção: o notebook faz `git init` na raiz extraída antes dos testes. Também registra `source_tree_sha256`, porque o
  Kaggle descompacta o ZIP e `dataset_source_sha256` sai `null`.
- Ensaio local do notebook inteiro, com os estágios de GPU simulados (tokenizer, predição e treino) e o restante real:
  todos os estágios de CPU passam, `compute_preflight_cuda` dá PASS e o status final é `SMOKE_ONLY`.
- Ambiente medido: Python 3.13.16, 2× Tesla T4 com 14,56 GiB, CUDA 13.0, torch 2.12.1+cu130, unsloth 2026.12.3,
  transformers 5.17.0, trl 1.15.0, peft 0.22.0. `torch.cuda.is_bf16_supported()` respondeu `true` na T4 (BF16
  emulado); o job continua FP16 e o preflight não usa esse valor para liberar BF16.
- SHA-256 dos outputs: `run_status.json` f6ad1865051a33e7c5bf21f1c78e8cf5960694f7efe76765dbc9d4449515e6ae,
  `environment.json` 53a346ee9a896b3e2e5befccdb2b8871b9c86e2cdee8d737cd64bf2054b39fc8,
  `evidence.json` 69df501dec677d72ce71011454f637e5eb2841126e87f13d506a0398af3f0b3c,
  `dataset_manifest.json` bf40366541c947add39ac93aa77858ce5566c6f6a719e8dee390836b4f4c4d28,
  `unittest.log` a690466fbc2dbfb4753f4365d7e027163345f00ed789e867079582a5bbf4d752,
  log do kernel d3533de193da4a244c1859a3b94c174a8e47f05f86fda0b02a0737898868f84d.
- `verify_artifacts.py`: INCOMPLETE (exit 2), como esperado.

### Tentativa 2 (o único retry autorizado, `max_retries: 1`): ERROR na predição do baseline

- Kernel v2, commit `f307c3ff6d9db6cef57cc54d105a917f4e643646`. Push 2026-12-06 15:09:43 UTC, cerca de 7 h 27 min na
  fila, execução 22:37:03 a 22:41:10 UTC (247 s). GPU gasta: 0,11 h. Na semana: 0,18 h de 30 h.
- A correção do `.git` funcionou. Passaram `unittest` (301 OK), `dataset_audit`, `scorer_sanity` (11/11),
  `compute_preflight_cuda` (PASS), `eval_subset` (IDs iguais aos versionados) e `truncation_guard` com o tokenizer
  real: PASS em train (4500) e val (500), o exemplo mais longo com 535 tokens para `max_length` 1024.
- Falhou `baseline_prediction` (64,5 s, `baseline100.jsonl` vazio). Não houve treino nem métricas.
- Causa raiz: com Unsloth 2026.12.3 e transformers 5.17.0, `unsloth/Qwen3.5-2B` carrega como VLM unificado e o
  "tokenizer" devolvido é um Processor. `tokenizer(formatted, ...)` passou o prompt no 1º argumento posicional, que no
  Processor é `images`: `ValueError: Incorrect image source`.
- Também no log: o Unsloth sobe os pesos para float32 ("Using float16 precision for qwen3_5 won't work! Using
  float32"); `bf16_supported=true` em `environment.json` vem do torch, mas o Unsloth informa Bfloat16 = FALSE na T4.
- Correção: `predict_kaggle.py` e `train_kaggle.py` usam o tokenizer de texto interno do Processor
  (`tok(text=...)`, `tok.decode`, `tok.eos_token`, `processing_class=tok`), e o treino só liga AMP FP16 quando os
  pesos estão em FP16 (com float32 roda em FP32 puro; nunca BF16).
- SHA-256: `run_status.json` b8e743368f8be367e05974415af82becec72a3c950e10cc721fcfaa6ebd3b1bd,
  `evidence.json` 44f11aa685b32b57fd75c5f7885aab8ee0d48a589fc4dda375e838dc134bdffc (`source_tree_sha256`
  9ae09cd7970b29c876b9b80e56591f120da96b84124b6cba2bfd28678cd7fe86),
  `truncation_guard.json` d95816ea48db228e74d30dcd83182de10d8143fc46167a14e457d1e4f2f270f6,
  `scorer_sanity.json` 6d31932774ae4d96c672431dd65c13766a5251a68e7a0ed966da6c4c7b25b720,
  `compute_preflight_cuda.log` 33e4fbdbe48e9a33ebdaffbaad84fce160bc75deb28830d3af91bd5c7cd9be5c,
  `baseline_prediction.log` 711c59ada478aa1a646b66350379b24964c737a033535bdd67a5d9f8650cc7e7,
  `unittest.log` b12cf6546ca0b3e010338a3a252e414b8dd8907112f7a81ec097e2df16e65de6.
- Os retries da autorização acabaram. Uma 3ª execução exige autorização nova do dono.

### Tentativa 3

Autorização renovada pelo dono em 2026-12-07 02:16 UTC: até 2 rodadas (1 + 1 retry após diagnóstico), mesmos tetos.

Resultado: _pendente_.

## Limitações

- A guarda de truncamento com o tokenizer real não rodou fora do Kaggle (Hugging Face bloqueado no ambiente do
  executor); roda como estágio do kernel e reprova a corrida antes do treino se algum exemplo não couber.
- O resume do Trainer HF em GPU não é exercitado no smoke de 20 passos (`save_steps=200`); fica para a #10.
- O manifesto preenchido não é versionado porque a auditoria provisória de CI exige artefato local ou `external`, e o
  schema do contrato #5 não aceita `external` nos splits. Versionados: o modelo e os hashes esperados.
