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
- **HANDOFF do executor não é veredito independente.** `PASS` no HANDOFF leva a issue a `REVIEW` com `independent_review: MISSING`. Só handoff autorizado, do claim terminal, encerra o lease. Repetição com os mesmos campos (status, head, pr, risk, follow_up, evidence) é idempotente; qualquer diferença para o mesmo claim vira conflito.
- **REVIEW em issue aberta.** O `REVIEW` posterior ao HANDOFF vigente, com o mesmo `head_sha` (e `pr`, se informado; para `BLOCKED`/`INVALIDATED` um `pr` divergente não desvincula o parecer, só gera aviso `review_pr_mismatch`) e revisor independente, aparece em `review` e em `handoff.independent_review`. `NEEDS_CHANGES` permite `resume`; `BLOCKED`/`INVALIDATED` bloqueiam a issue. Independência = chave de identidade canônica (NFKC, espaços colapsados, invisíveis removidos, casefold) diferente da de todos os executores dos claims; revisão do próprio executor é ignorada com aviso. Uma renovação nunca apaga HANDOFF `BLOCKED`/`INVALIDATED` (flag `stale_blocking_handoff`).
- **Ordem cronológica.** Comentários são ordenados por `(instante UTC parseado, id)`; `created_at` ilegível em CLAIM/HANDOFF/REVIEW marca `unparseable_*`. `lease_until` é exibido com a precisão original.
- **Paths ocupados** = união dos paths do corpo da issue e de **todos** os claims. Issue com claim e escopo indeterminado (sem paths, inválido ou CLAIM ilegível) bloqueia as demais com `active_claim_scope_unknown:#N`. Conflito vale também entre issues já em `CLAIMED`/`RUNNING`/`REVIEW` (bloqueia `resume`).
- **Idempotência só vale para claim ativo.** `claim`/`resume` repetidos respondem `already_claimed` apenas se o claim vigente está ativo (sem lease vencido, flags ou estado fora de `CLAIMED`/`RUNNING`) e o payload confere; senão são recusados. Um `resume` nunca é idempotente sobre o próprio claim expirado, e o `timestamp` da renovação deve ser posterior ao claim vigente. Texto cujo `lease_until` não seria posterior a `--now` é recusado.
- **Entrada validada e texto verificado.** Branch `issue/N-slug`, `--timestamp` em segundos com `Z`, `--lease-hours` 1..168, `--pr` >= 1, campos de linha única sem controle/espaços nas bordas. Todo texto gerado é relido pelo próprio parser (`parse_claim`/`parse_handoff`) antes de ser devolvido.
- **Bloqueios persistem na renovação.** HANDOFF ou REVIEW `BLOCKED`/`INVALIDATED` de um claim substituído continua bloqueando (`stale_blocking_*`) até resolução explícita fora do orquestrador. HANDOFF anterior ao seu claim é inválido (`handoff_before_claim`) e nunca encerra lease.
- **Paths de todos os claims** (inclusive substituídos) ficam reservados; um CLAIM ilegível torna o escopo da issue indeterminado mesmo havendo outro claim válido. `--timestamp` no futuro em relação a `--now` é recusado.
- **Adapter real** exige `id`, `created_at`, `updated_at` e `body` em cada comentário, e rejeita identidade duplicada entre páginas. Coleções malformadas no fixture e lease legado absurdo viram erro estruturado (7 / `unparseable_claim`). Mensagens de erro nunca ecoam o valor inválido.
- **Releitura T1/T2** compara issues abertas (corpo, estado, comentários), PRs e dependências consultadas; também em `handoff`.
- **Gate.** O orquestrador não verifica gates científicos. `ready` só é verdadeiro com `--gates-verified N` informado pelo coordenador. Sem isso a issue sai como candidata estrutural (`state: READY`, `ready: false`).
- **Sem exceções automáticas.** Dependências condicionais e exclusões de path (ex.: #25 vs #6) não são resolvidas por tabela: o MVP reporta conflitos e o coordenador decide.
- Texto gerado recusa token (GitHub, HF, `sk-`, AWS, Google), chave privada, e-mail, caminho absoluto privado (inclusive entre crases/aspas) ou de drive Windows; diagnósticos (`warnings`) nunca ecoam valores sensíveis.
- Dependências/escopo ambíguos fecham: `owner/repo#N`, `GH-N`, `#N` colado a texto, bloco de código na seção, `N/A`/`TBD` ou arquivo na raiz sem `/` no escopo. Qualquer comentário HTML na seção Dependências é recusado (declaração oculta).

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
pr: #N                      # opcional: head_sha já amarra o commit; se presente, deve bater com o HANDOFF (exigido só para PASS/NEEDS_CHANGES)
verdict: PASS
head_sha: <40 hex>
reviewer: ...
```

Leitura tolerante às duas gerações anteriores (campos nomeados sem `claim_id`; prosa com `lease until ISO`, `lease_until: ISO` ou `lease Nh`). Um CLAIM legado tem id `legacy:<id do comentário>`. Entre claims legados *consistentes* (executor/base/branch conhecidos não divergem em NENHUM ponto da cadeia; campo ausente não faz ponte), o mais recente é o vigente (aviso `legacy_chain_assumed`); se divergem, ambos ficam terminais e a issue vira `claim_conflict`. Um claim v1 sobre um claim legado sem `renews` é conflito.

## Limitações conhecidas

- Comentários do GitHub não são lock atômico. O desenho releitura T1/T2 reduz a janela de corrida, não a elimina; só o coordenador único dá exclusão. Nenhum vencedor automático.
- `RUNNING` só aparece com PR aberto, **do mesmo repositório** (PR de fork ou de origem desconhecida não conta), ligado por linha `Closes/Fixes/Resolves/Refs/Issue #N[, #M]` no corpo (marcador de lista `-`/`*` aceito). Branches locais são invisíveis.
- Veredito dos pareceres em prosa (ex.: "REV35-R1 PASS") não é lido; a evidência precisa estar em bloco `REVIEW` ou ser informada por `--verified-done`.
- Não lê `RunManifest` nem valida schemas da #3 (follow-up).
- #6 e #8 aparecem READY pelo DAG oficial (dependem só da #3); a espera pelo contrato da #5 é decisão de sequenciamento do coordenador, fora do orquestrador.

Testes: `python -m unittest discover -s harness/tests/orchestrator` (CPU, sem rede, sem credenciais).
