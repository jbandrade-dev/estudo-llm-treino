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

Comando (no PC do dono, onde está a credencial):

```
python scripts/kaggle_ops.py prepare --user jbandrade
python scripts/kaggle_ops.py upload-dataset
python scripts/kaggle_ops.py push --mode smoke --steps 20 --authorization reports/01A/authorization_smoke.json --quota-seconds <quota>
```

Resultado: _pendente_.

## Limitações

- A guarda de truncamento com o tokenizer real não rodou fora do Kaggle (Hugging Face bloqueado no ambiente do
  executor); roda como estágio do kernel e reprova a corrida antes do treino se algum exemplo não couber.
- O resume do Trainer HF em GPU não é exercitado no smoke de 20 passos (`save_steps=200`); fica para a #10.
- O manifesto preenchido não é versionado porque a auditoria provisória de CI exige artefato local ou `external`, e o
  schema do contrato #5 não aceita `external` nos splits. Versionados: o modelo e os hashes esperados.
