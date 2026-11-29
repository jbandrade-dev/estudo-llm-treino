# Registro de decisões procedimentais

Registro de decisões procedimentais e limitações de governança que não são ADRs.
ADRs aceitos em `docs/adr/` não são alterados por este arquivo. Cada entrada
fica `PROPOSTO` até aceite humano na revisão do PR que a introduz.

## D-27-01 — CircleCI verde é gate procedimental (I1)

- Estado: ACEITO como provisório pelo dono em 2026-11-28 (chat do projeto; registrado após o merge do PR #31). Vale somente até a proteção técnica da `main` entrar em vigor (issue #34); a partir daí o gate deixa de ser apenas procedimental. Origem: PROPOSTO (issue #27, follow-up REV04 R2).
- Contexto: o PASS da REV04 R2 refere-se exclusivamente ao bootstrap no SHA
  `e7def128517b6136b2d3684858007fd02e2884d2` (PR #26), que não é alterado aqui.
  O revisor recebeu 403 ao consultar proteção de branch/rulesets. A sessão que
  preparou este registro não tinha acesso à API do GitHub nem ao painel
  CircleCI. Por isso não verificou essas configurações, nem habilitou gastos,
  nem alterou permissões.
- Decisão: enquanto não houver proteção técnica verificável (branch protection
  ou ruleset exigindo o status `cpu-check`, verificado por pessoa com
  permissão de administração), CircleCI verde é **gate procedimental**. Não é
  garantia técnica de bloqueio de merge. O merge permanece humano, e a
  pessoa que faz o merge confirma o status verde no head final.
- Encerramento: registrar evidência (captura ou export da regra, data, SHA) em
  alteração revisada posterior. Sem isso, a limitação continua vigente.

- Evidência de encerramento de I1 (issue #34): em 2026-11-28T18:13:19Z, foi criado e verificado via API do GitHub o ruleset [28301934](https://github.com/jbandrade-dev/estudo-llm-treino/rules/28301934), `active`, aplicável exatamente a `refs/heads/main`, sem atores de bypass (`current_user_can_bypass: never`). Requer pull request e `ci/circleci: cpu-check`, com atualização obrigatória em relação à base (`strict_required_status_checks_policy: true`); bloqueia exclusão e atualização não fast-forward. A leitura de `/branches/main` confirmou `protected: true` e a leitura de `/rules/branches/main` confirmou as quatro regras efetivas. SHA da main na verificação: `1eff35ec49ab1fa6b93c030c939269662e90a79f` (inalterado pela configuração).
- SHA-256 dos exports originais: ruleset `03c8a62c9ecfde874a5cb77163e0ad2c3da4eda0165b88f2115b73d2b7a9c106`; regras efetivas `aa7a34a7cc50fe11f78a68ce987fb3513b0e447b722720f91e603e1168abe6ce`. Evidência registrada no [comentário da #34](https://github.com/jbandrade-dev/estudo-llm-treino/issues/34#issuecomment-7243630061).
- Limitações: não foi executada tentativa real de merge com CI vermelho; o contexto do status é obrigatório, sem vínculo a um ID de integração não confirmado. Aprovação nativa do GitHub não é exigida (uma única conta operacional); revisão independente, conferência do SHA final, aceite humano e merge humano continuam obrigatórios pelo protocolo. A antiga D-27-01 procedimental deixa de ser o único mecanismo de controle do CI, sem alterar gates científicos ou ADRs.

## D-27-02 — Auditoria de manifestos é diagnóstico provisório

- Estado: ACEITO como provisório pelo dono em 2026-11-28 (chat do projeto; registrado após o merge do PR #31). Origem: PROPOSTO (issue #27).
- Decisão: `audit:manifests-scientific` é diagnóstico, não certificação de
  integridade (`certifies_integrity: false` no relatório). #3 e #5 podem
  desenvolver e validar seus contratos sem depender desse gate. Ele só pode
  ser usado como gate de manifestos reais depois do fechamento de #27, com M3
  comprovado (chaves duplicadas, flags com tipos incorretos, artefato local
  ausente) e revisão independente registrada. Não há dependência de início
  entre #3/#5 e #27.

## D-27-03 — Definições JSON Schema versus instâncias

- Estado: ACEITO como provisório pelo dono em 2026-11-28 (chat do projeto; registrado após o merge do PR #31). Origem: PROPOSTO (issue #27).
- Decisão: um candidato a manifesto é definição JSON Schema somente se o nome
  termina em `.schema.json` **e** `$schema` aponta para um meta-schema
  json-schema.org. Qualquer sinal isolado falha. Definições são auditadas
  sem aplicar regras de instância à estrutura de palavras-chave. Palavras-chave
  desconhecidas são auditadas como conteúdo de instância (fail-closed).
  Instâncias continuam sujeitas a todas as verificações. Esta convenção é de
  classificação no auditor provisório e não define contrato canônico de #3/#5.

## D-27-04 — Política para manifestos YAML (M13)

- Estado: ACEITO como provisório pelo dono em 2026-11-28 (chat do projeto; registrado após o merge do PR #31). Origem: PROPOSTO (issue #27).
- Decisão: manifestos YAML/TOML/JSON5/JSONC são rejeitados como formato não
  suportado. Apenas JSON/JSONL são auditados. Adotar outro formato exige
  decisão nos contratos #3/#5 e extensão do auditor com as mesmas garantias.

## D-27-05 — Execução duplicada do selftest (I2)

- Estado: ACEITO como provisório pelo dono em 2026-11-28 (chat do projeto; registrado após o merge do PR #31). Origem: PROPOSTO (issue #27).
- Decisão: `python scripts/kaggle_ops.py selftest` reexecuta
  `unittest discover -s tests`, o que roda `tests/ci` duas vezes no CircleCI.
  Aceita-se a duplicação (custo de CPU pequeno, `resource_class: small`)
  para preservar a verificação offline de empacotamento Kaggle (ZIP,
  metadata privada, sem requisições remotas). Uma alternativa sem
  duplicação exige mudar `scripts/kaggle_ops.py` e a allowlist CircleCI em
  alteração revisada própria.

## D-27-06 — Entradas de teste negativas versus evidência científica

- Estado: ACEITO como provisório pelo dono em 2026-11-28 (chat do projeto; registrado após o merge do PR #31). Origem: PROPOSTO (issue #27).
- Decisão: manifestos sob `tests/**/fixtures/` são rotulados `test-input` no
  relatório (`manifest_roles`) e nunca contam como evidência. O rótulo não
  isenta o arquivo de auditoria. Somente os caminhos explícitos de
  `NEGATIVE_MANIFEST_FIXTURES` têm achados omitidos, e a auditoria falha se
  algum deles deixar de falhar. Um PASS só tem valor de integridade de
  artefato para entradas `verified-local` (hash recalculado). Entradas
  `external-unverified` têm apenas o formato do hash verificado. O cross audit
  de #3 não certifica a integridade do manifesto canônico: o auditor não
  valida campos obrigatórios nem o contrato de #3/#5.

## D-27-07 — Ferramentas legadas (B2) e hashes de dependências (B4)

- Estado: PROPOSTO (issue #27). B4 resolvido na #33. B2 resolvido na #35.
- B2: **RESOLVIDO na issue #35.** `ci_install_deps.py`, `test_ci_install_deps.py`,
  `audit_workflow_file` e os testes dela foram removidos. Nenhum outro código
  os importava (grep registrado no PR da #35). Nenhum gate mudou.
- B4: **RESOLVIDO na issue #33.** `tests/ci/requirements.txt` agora traz
  `--hash=sha256:...` para os wheels cp311 linux x86_64 (manylinux e
  musllinux) de `PyYAML==6.0.3` e `numpy==2.2.6`, obtidos do PyPI e
  conferidos com `pip download`/`pip hash`. O `pip install` do CircleCI usa
  `--require-hashes`, e a allowlist de `tests/ci/ci_audit_policy.py` aceita só
  essa forma do comando. Comandos e saídas estão no PR da #33. Versões e
  dependências não mudaram.

## D-27-08 — Evidência Git: índice/HEAD versus work tree (REV27-R1 R27-1/R27-3)

- Estado: ACEITO como provisório pelo dono em 2026-11-28 (chat do projeto; registrado após o merge do PR #31). Origem: PROPOSTO (issue #27).
- Decisão: a auditoria de manifestos sempre lê os bytes do work tree. O Git
  apenas qualifica esses bytes. Desde REV27-R2, `snapshot_verified: true`
  (com `snapshot_commit`) segue a prova de D-27-10, não `git diff`. A
  afirmação cobre apenas `snapshot_paths_checked`. `git_head` sozinho não
  afirma que os bytes auditados pertencem ao commit.
- O runner usa `evidence_mode: git-snapshot` por padrão (comando CircleCI
  inalterado). Nesse modo, qualquer problema de snapshot falha, inclusive
  ausência de índice Git ou HEAD sem commit. `--local-diagnostic` rebaixa
  esses casos a avisos e o relatório declara sempre `snapshot_verified:
  false` e `snapshot_commit: null`, mesmo com árvore limpa (R27-R2-04). Esse
  relatório não é evidência do SHA. O cross audit com overlay staged de #3
  deve usar `--local-diagnostic` ou um commit temporário.
- `must_exist_in_git: true` exige entrada no índice Git cujo blob tenha o
  SHA-256 declarado, nos dois modos. Bytes locais iguais não bastam. Sem
  índice Git, a flag falha por falta de prova. Artefatos rastreados com blob
  conferido ficam `verified-git-blob`. Os que só tiveram os bytes locais
  conferidos ficam `verified-local`.
- Candidato removido do índice mas presente no HEAD e artefato declarado
  externo que está rastreado mas ausente do disco também impedem
  `snapshot_verified`, porque o Git guarda bytes que a auditoria não leu.
  Desde REV27-R3 (R27-R3-01), o artefato externo ausente do disco conta como
  guardado pelo Git quando HEAD, índice (qualquer modo) ou entrada em
  conflito têm conteúdo no caminho, inclusive após `git rm` staged, como
  diretório ou com outra caixa. Esses caminhos entram na prova
  (`git_state: held-by-git`). `local-diagnostic` pode passar com aviso de
  discrepância, sem afirmar snapshot. Só é externo de fato o caminho que o
  Git não guarda (`absent-from-git`).
- Candidato rastreado ausente do disco, ou de tipo diferente do registrado no
  índice (arquivo regular substituído por diretório), falha nos dois modos.
  Na varredura de segredos, esses caminhos são listados com aviso
  (`tracked_missing_not_scanned`), porque os bytes do índice não são varridos.
- Limitação: o hash é sobre bytes brutos. Com conversão de EOL no checkout,
  artefatos de texto devem ser marcados `-text` em `.gitattributes`. Não há
  verificação contra colisão SHA-1 de objetos Git (fora de escopo).

## D-27-10 — Prova de snapshot por inventário HEAD/índice e bytes brutos (REV27-R2 R27-R2-01/02)

- Estado: ACEITO como provisório pelo dono em 2026-11-28 (chat do projeto; registrado após o merge do PR #31). Origem: PROPOSTO (issue #27).
- Contexto: em 7dd1eb0 a prova dependia de `git diff` e do inventário do work
  tree. Um candidato substituído por diretório sumia do inventário, e flags
  `assume-unchanged`/`skip-worktree` escondiam bytes locais diferentes do
  blob de HEAD. Nos dois casos o relatório afirmava `snapshot_verified`.
- Decisão: a prova não usa `git diff`. Entram todos os candidatos de
  `git ls-tree -r HEAD` e do índice (`git ls-files --stage`), existam ou não
  no disco, além dos caminhos auditados e artefatos verificados. Para cada
  caminho, exige-se: rastreado e presente em HEAD; blob regular em HEAD
  (modo `100644`/`100755`); entrada do índice igual à de HEAD (modo e object
  id); nenhuma flag `assume-unchanged`/`skip-worktree` (rejeitada mesmo com
  bytes iguais); arquivo regular no work tree; e bytes brutos do work tree
  idênticos ao blob bruto de HEAD (`git cat-file blob`, sem filtros, com
  `--no-replace-objects`).
- EOL: diferença só de CRLF/LF é relatada como tal e também impede o
  snapshot, porque a auditoria leu bytes convertidos, não o blob. Checkouts
  Windows com `core.autocrlf=true` devem usar `--local-diagnostic` ou
  checkout LF. Não há certificação por normalização.
- Fora de escopo: colisão SHA-1, adulteração do banco de objetos, filtros
  customizados, links simbólicos além do modo registrado e alterações
  concorrentes durante a auditoria.

## D-27-11 — Chave de digest ao lado de `path` (REV27-R2 R27-R2-03)

- Estado: ACEITO como provisório pelo dono em 2026-11-28 (chat do projeto; registrado após o merge do PR #31). Origem: PROPOSTO (issue #27).
- Decisão: os predicados foram harmonizados. Toda chave que o auditor valida
  como digest (`sha256`, `*_sha256`, `*_hash` em qualquer grafia com
  fronteira visível, e `hash`/`digest`/`checksum`/...) falha quando está num
  objeto com `path` e sem `sha256`, porque sugere integridade do arquivo sem
  verificá-la. Hash de outro objeto (dataset, config) fica fora do objeto que
  nomeia `path` e recebe só verificação de formato.
- Limite: é regra do auditor provisório. Não altera nem amplia o contrato de
  #3/#5. Se um fixture de #3/#5 legítimo for afetado no cross audit, a
  resolução é decisão revisada (renomear fora dos padrões de candidato,
  `NEGATIVE_MANIFEST_FIXTURES` ou revisão desta regra), não mudança
  unilateral em #3/#5.

## D-27-12 — Componentes de caminho com ponto/espaço terminal (REV27-R4 R27-R4-01)

- Estado: ACEITO como provisório pelo dono em 2026-11-28 (chat do projeto; registrado após o merge do PR #31). Origem: PROPOSTO (issue #27).
- Contexto: no Windows, `payload.bin.`, `payload.bin ` e `payload./part.bin`
  resolviam para o arquivo de HEAD, mas o caminho registrado era o texto
  original. Após `git rm` do arquivo real, o alias era classificado como
  externo de fato e o snapshot era afirmado para o mesmo HEAD que antes
  falhava.
- Decisão: `path` de artefato com componente bruto (separado por `/` ou `\`)
  terminado em `.` ou espaço ASCII falha nos dois modos, antes da resolução
  no sistema de arquivos e da classificação externa. O caminho não é
  normalizado. A regra é lexical e não depende da plataforma.
- Compatibilidade: segue a parte de ponto/espaço terminal do
  `PATH_ALIASES_PATTERN` de #3 em `44821efc144c65ec31d0f0fbe285b9b3c4c48106`,
  sem alterá-lo. O auditor continua aceitando segmentos `.` e o separador `\`
  e não aplica as regras de nome curto `~N` nem de dispositivos, por falta de
  evidência nesta revisão. Não foi verificada compatibilidade com contrato
  de caminho de #5.

## Pendências mantidas após REV27-R2

- B4 (hashes de dependências) continua bloqueado conforme D-27-07. I1 continua
  gate procedimental conforme D-27-01. Nenhum dos dois foi resolvido nem
  presumido aceito.

## D-27-09 — Contabilização de testes por módulo (REV27-R1 R27-6)

- Estado: ACEITO como provisório pelo dono em 2026-11-28 (chat do projeto; registrado após o merge do PR #31). Origem: PROPOSTO (issue #27).
- Decisão: cada `test_*.py` esperado num alvo precisa de pelo menos um teste
  unittest aprovado (`details.modules`). Hook `load_tests` com suíte vazia,
  módulo só com funções pytest e módulo inteiramente pulado falham, mesmo com
  um módulo irmão positivo. As exceções exigem declaração em
  `TEST_MODULES_WITHOUT_POSITIVE_TESTS`, com motivo e em alteração revisada.
  A lista está vazia. A contagem atribui o teste ao módulo da classe
  `TestCase`. Isso é contabilidade, não sandbox contra código de teste, e não
  pretende detectar toda sabotagem. A revisão independente continua
  responsável por verificar a cobertura pretendida.

## Escopo de R27-2, R27-4 e R27-5 (sem nova decisão de contrato)

- R27-2: JSONL segue a mesma regra de candidatura que JSON (nome com
  `manifest` ou diretório `manifests/` em qualquer nível, sem diferenciar
  maiúsculas). Cada registro é auditado como instância.
- R27-4: o contexto de flag de uma propriedade passa para
  `allOf`/`anyOf`/`oneOf`/`then`/`else`, mas não para `not`/`if`. Dados
  concretos em `examples`/`default`/`const`/`enum` têm flags e aliases
  validados. Falsos negativos conhecidos estão documentados em
  `tests/ci/README.md` (`$ref`, `not`). Isso não é certificação de schema.
- R27-5: campos genéricos `sha256`/`*_sha256`/`*_hash` são validados em
  qualquer grafia com fronteira de palavra visível (camelCase, hífen,
  maiúsculas com separador). `DATASETHASH` sem fronteira não é reconhecido.
  Mapas de hash continuam restritos às chaves listadas.
