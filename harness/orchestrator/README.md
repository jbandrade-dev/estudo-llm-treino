# Orquestrador H03 (#7): fila derivada, claim, lease e handoff

CLI local, somente leitura. **Não posta comentários, não faz dispatch, não usa GPU nem gasta.** Quem posta CLAIM/HANDOFF continua sendo o coordenador autorizado (ADR-0001, D-27-01). O MVP gera o texto do comentário em *dry-run*; não existe `--apply`.

```
python -m harness.orchestrator list-ready --repo OWNER/REPO --now 2026-11-28T16:00:00Z [--gates-verified 6,8] [--verified-done 2,3] [--format json]
python -m harness.orchestrator status 7 --repo OWNER/REPO --now ...
python -m harness.orchestrator claim 7 --repo OWNER/REPO --now ... --executor "..." --coordinator "..." --base-sha <40hex> --branch issue/7-slug [--timestamp ISO] [--lease-hours 3]
python -m harness.orchestrator resume 7 --repo OWNER/REPO --now ... --expected-head <40hex> [--executor ...] [--timestamp ISO]
python -m harness.orchestrator handoff 7 --repo OWNER/REPO --now ... --claim-id <id> --status PASS --head-sha <40hex> [--pr N] --risk ... --follow-up ... --evidence ...
```

`--fixture arquivo.json` substitui `--repo` para rodar offline (`FakeAdapter`). `--now` é sempre injetado, nunca lido do relógio. O adapter real usa `gh api` REST (somente GET, sem `shell=True`, timeout, paginação manual, falha fechada).

Códigos de saída: 0 ok · 2 uso inválido · 3 recusado (não ready, dependência, estado) · 4 conflito (claims, paths, corrida T1/T2) · 5 reservado a parse · 7 leitura falhou ou incompleta.

## Regras que o código aplica (fail-closed)

- **Autoria.** Só CLAIM/HANDOFF/REVIEW de logins autorizados (`--coordinator-login`, padrão `jbandrade-dev`) valem. Comentário de terceiro com a palavra CLAIM só gera aviso `unauthorized_*`.
- **Nunca libera execução:** CLAIM malformado, comentário editado, issue do campo divergente do endpoint, campo duplicado, claims conflitantes, cadeia de renovação ambígua, troca de executor sem transferência explícita, paginação incompleta, dependência ausente/indisponível/`not_planned`, ciclo, gate não verificado, path com alias Windows ou conflito de paths (inclusive com claim de lease expirado ou em revisão).
- **Lease expirado sem handoff** fica `CLAIMED` + `lease_expired`; nunca volta a READY. Limite exclusivo: `now >= lease_until` expira. Fração com 7 dígitos é truncada a microssegundos (nunca arredondada para cima); `lease 3h` conta a partir do `created_at` do comentário.
- **DONE de dependência** exige issue fechada `completed` **e** evidência de revisão: bloco `REVIEW` (verdict PASS, autor autorizado, `reviewer` ≠ executor dos claims) ou `--verified-done` (evidência humana explícita do coordenador, ecoada na saída). H00 (#2) é a exceção documental já aceita. Dependências transitivas, inclusive fechadas, são seguidas.
- **HANDOFF do executor não é veredito independente.** `PASS` no HANDOFF leva a issue a `REVIEW` com `independent_review: MISSING`. Só handoff autorizado, do claim terminal, encerra o lease. Repetição byte-equivalente é idempotente; handoff diferente para o mesmo claim vira conflito.
- **Gate.** O orquestrador não verifica gates científicos. `ready` só é verdadeiro com `--gates-verified N` informado pelo coordenador. Sem isso a issue sai como candidata estrutural (`state: READY`, `ready: false`).
- **Sem exceções automáticas.** Dependências condicionais e exclusões de path (ex.: #25 vs #6) não são resolvidas por tabela: o MVP reporta conflitos e o coordenador decide.
- Texto gerado recusa token, e-mail, caminho absoluto privado ou de drive Windows.

## Formato (provisório, `claim/v1`)

```
CLAIM
schema: claim/v1            # opcional na leitura
issue: #7
coordinator: ...
executor: ...
timestamp_utc: 2026-11-28T15:37:59Z      # segundos, fixado na intenção original
base_sha: <40 hex>                       # base original, nunca substituída
branch: issue/7-slug
paths: a/, b/
lease_until: 2026-11-28T18:37:59Z
claim_id: <12 hex>          # sha256("N|executor|base_sha|timestamp_utc") UTF-8, 12 primeiros hex
renews: <claim_id | legacy:<id do comentário> | id do comentário>   # renovação
expected_head_sha: <40 hex>              # só em resume
```

```
HANDOFF
issue: #7
claim_id: <id do claim terminal>
status: PASS|NEEDS_CHANGES|BLOCKED|INVALIDATED|INCONCLUSIVO     # enum review_verdict
head_sha: <40 hex>
pr: #N | null
risk: ... ; follow_up: ... ; evidence: ...
```

```
REVIEW                      # evidência de revisão independente, postada pelo coordenador
issue: #3
verdict: PASS
head_sha: <40 hex>
reviewer: ...
```

Leitura tolerante às duas gerações anteriores (campos nomeados sem `claim_id`; prosa com `lease until ISO`, `lease_until: ISO` ou `lease Nh`). Um CLAIM legado tem id `legacy:<id do comentário>`. Entre claims legados, o mais recente é o vigente (aviso `legacy_chain_assumed`). Um claim v1 sobre um claim legado sem `renews` é conflito.

## Limitações conhecidas

- Comentários do GitHub não são lock atômico. O desenho releitura T1/T2 reduz a janela de corrida, não a elimina; só o coordenador único dá exclusão. Nenhum vencedor automático.
- `RUNNING` só aparece com PR aberto ligado por `Closes/Fixes/Resolves/Refs/Issue #N` no corpo. Branches locais são invisíveis.
- Veredito dos pareceres em prosa (ex.: "REV35-R1 PASS") não é lido; a evidência precisa estar em bloco `REVIEW` ou ser informada por `--verified-done`.
- Não lê `RunManifest` nem valida schemas da #3 (follow-up).
- #6 e #8 aparecem READY pelo DAG oficial (dependem só da #3); a espera pelo contrato da #5 é decisão de sequenciamento do coordenador, fora do orquestrador.

Testes: `python -m unittest discover -s harness/tests/orchestrator` (CPU, sem rede, sem credenciais).
