# Harness Spec — issue-driven development
## Contrato de operação
GitHub é a fonte canônica: issue = unidade de trabalho; ADR = decisão; PR = implementação; relatório versionado = evidência; CI = verificação. Não manter uma segunda fila manual em STATE.json. Um snapshot derivado pode ser produzido pelo harness, nunca editado como autoridade. O AIOS pode coordenar via adaptador, mas execução manual por qualquer LLM é suportada desde o primeiro dia.
## Workflow
1. Coordenador seleciona issue aberta com dependências fechadas como completed e gates verificados; se PR de documentação não integrado, aguardar bootstrap.
2. Coordenador atribui modelo/operador em comentário CLAIM (issue, modelo, timestamp UTC, base SHA, branch, escopo, lease_until). GitHub assignee humano não equivale a identidade LLM. Um único coordenador ou lock externo serializa claims; comentários sozinhos não são lock atômico. Se concorrência ou lease expirado, não iniciar sem coordenação.
3. Executor lê AGENTS.md, REDD, ADRs, issue e arquivos vinculados; verifica base SHA; cria branch issue/<numero>-<slug> e worktree independente. Não altera arquivos fora do escopo nem outros worktrees. Subtarefas novas viram issue, mudanças de contrato viram ADR.
4. Implementa, testa CPU, registra comandos/saídas e limitações. Job GPU só com preflight e orçamento explícito. Nunca vazar segredo. Não alterar gold para aprovar.
5. PR menciona issue e ADR; lista arquivos, comandos, resultados, hashes, gates, riscos, follow-ups. Não fechar issue via PR de rascunho. Revisor independente verifica reproduzibilidade e critérios; não basta aprovação do próprio LLM.
6. Coordenador integra apenas após CI e revisão; fecha issue como completed se critérios atendidos (resultado negativo científico válido pode completar issue). Bloqueado continua aberto com motivo. Se necessário retomar a partir de checkpoint, sem repetir treino automaticamente.
## Estados e políticas
BACKLOG -> READY -> CLAIMED -> RUNNING -> REVIEW -> DONE; BLOCKED/FAILED/INVALIDATED com motivo, evidência e reentrada explícita. Estado de execução derivado de comentários estruturados, PR e fechamento; label opcional como visualização. Nenhum job remoto lançado pelo mero fechamento de issue.
## Papéis
Diretor humano: prioridade e orçamento. Coordenador: DAG, conflitos e leases. Executor: implementação; especialista de dados/ML/matemática sob demanda. Revisor: independente, acessa logs e referência. Infra: credenciais e GPU. Agentes são substituíveis; modelo e versão registrados, não prescritos.
## MVP e evolução
MVP manual via GitHub, CLI local e schemas; depois comando list-ready, claim, validate-run, report. Adaptador AIOS opcional, leitura do GitHub e dispatch autorizado. Sem daemon autônomo nem serviço MLflow/DVC obrigatório antes de validar necessidade. Teste de concorrência, idempotência, timeout, quota, retomada e segurança antes de automatizar dispatch.
