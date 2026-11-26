# Registro de decisões procedimentais

Registro de decisões procedimentais e limitações de governança que não são ADRs.
ADRs aceitos em `docs/adr/` não são alterados por este arquivo. Cada entrada
fica `PROPOSTO` até aceite humano na revisão do PR que a introduz.

## D-27-01 — CircleCI verde é gate procedimental (I1)

- Estado: PROPOSTO (issue #27, follow-up REV04 R2).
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

## D-27-02 — Auditoria de manifestos é diagnóstico provisório

- Estado: PROPOSTO (issue #27).
- Decisão: `audit:manifests-scientific` é diagnóstico, não certificação de
  integridade (`certifies_integrity: false` no relatório). #3 e #5 podem
  desenvolver e validar seus contratos sem depender desse gate. Ele só pode
  ser usado como gate de manifestos reais depois do fechamento de #27, com M3
  comprovado (chaves duplicadas, flags com tipos incorretos, artefato local
  ausente) e revisão independente registrada. Não há dependência de início
  entre #3/#5 e #27.

## D-27-03 — Definições JSON Schema versus instâncias

- Estado: PROPOSTO (issue #27).
- Decisão: um candidato a manifesto é definição JSON Schema somente se o nome
  termina em `.schema.json` **e** `$schema` aponta para um meta-schema
  json-schema.org. Qualquer sinal isolado falha. Definições são auditadas
  sem aplicar regras de instância à estrutura de palavras-chave. Palavras-chave
  desconhecidas são auditadas como conteúdo de instância (fail-closed).
  Instâncias continuam sujeitas a todas as verificações. Esta convenção é de
  classificação no auditor provisório e não define contrato canônico de #3/#5.

## D-27-04 — Política para manifestos YAML (M13)

- Estado: PROPOSTO (issue #27).
- Decisão: manifestos YAML/TOML/JSON5/JSONC são rejeitados como formato não
  suportado. Apenas JSON/JSONL são auditados. Adotar outro formato exige
  decisão nos contratos #3/#5 e extensão do auditor com as mesmas garantias.

## D-27-05 — Execução duplicada do selftest (I2)

- Estado: PROPOSTO (issue #27).
- Decisão: `python scripts/kaggle_ops.py selftest` reexecuta
  `unittest discover -s tests`, o que roda `tests/ci` duas vezes no CircleCI.
  Aceita-se a duplicação (custo de CPU pequeno, `resource_class: small`)
  para preservar a verificação offline de empacotamento Kaggle (ZIP,
  metadata privada, sem requisições remotas). Uma alternativa sem
  duplicação exige mudar `scripts/kaggle_ops.py` e a allowlist CircleCI em
  alteração revisada própria.

## D-27-06 — Entradas de teste negativas versus evidência científica

- Estado: PROPOSTO (issue #27).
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

- Estado: PROPOSTO (issue #27). B4 **bloqueado**.
- B2: `ci_install_deps.py` e `audit_workflow_file` não são usados pelo job
  CircleCI. Permanecem apenas com os próprios testes e são candidatos a
  remoção em alteração revisada. A remoção não foi feita aqui para não mudar
  o escopo de testes aceito no bootstrap.
- B4: `tests/ci/requirements.txt` fixa versões (`PyYAML==6.0.3`,
  `numpy==2.2.6`), mas não hashes. Hashes `--require-hashes` dependem dos
  artefatos publicados para `cimg/python:3.11.14` (linux x86_64) e exigem
  acesso ao PyPI ou `pip download`/`pip hash` nessa plataforma. A sessão não
  tinha rede nem permissão de instalação, então nenhum hash foi inventado.
  Desbloqueio: alguém com rede gera os hashes na plataforma do CI, registra
  comando e saída, e a mudança no comando `pip install` passa pela allowlist
  CircleCI com revisão independente.
