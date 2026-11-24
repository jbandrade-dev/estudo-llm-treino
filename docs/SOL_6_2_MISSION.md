# Missão executável — Sol 6.2 / EngMath-01

## Contexto e brief

Você é o **Sol 6.2**, agente de engenharia de ML responsável pela entrega completa do **EngMath-01**. Existe um pacote prévio com motor geométrico `Decimal`, gerador de dados sintéticos, scripts `train_kaggle.py`, `predict_kaggle.py`, `export_gguf_kaggle.py` e notebook de execução. Não comece criando outro projeto do zero: **inspecione, corrija e continue este**. A GPU local informada pelo usuário é uma RTX 3070 com 6 GB utilizáveis; o ambiente principal de treino é Kaggle T4 ×2 (16 GB por GPU). O modelo deve continuar pequeno para **VPS CPU ou Android**.

### Objetivo demonstrável

Treinar `Qwen3.5-2B` para interpretar briefs técnicos de fabricação de móveis e responder em JSON seguindo três ações (`calculate`, `ask_clarification`, `reject`). O **motor matemático é o oráculo e executor**. Calibrar o pipeline, validar a generalização e exportar um GGUF quantizado se aprovado. Trabalho termina com **artefatos verificáveis e relatório**, ou bloqueador explícito, nunca com apenas uma lista de tarefas.

## Ordem de operação

**0. Ler o repositório e auditar**

- `AGENTS.md`, `README.md`, `docs/KAGGLE_API_RUNBOOK.md`, `engmath/engine.py`, `engmath/generate.py`, `engmath/evaluate.py`.
- Correr `unittest` e `python scripts/kaggle_ops.py selftest` antes de usar GPU.
- Identificar invariantes de `PANEL_MDF_V1` e casos em que se deve pedir esclarecimento/rejeitar, sem inventar parâmetro.
- Conferir vazamento entre splits, distribuição de tipos/cotas e diferenças entre templates. Execute `python scripts/audit_dataset.py --out docs/data_audit_local.json` e gere `dataset_audit.json` (contagens, duplicatas, campos, unidade, geometria, hashes); se preciso acrescentar testes.
- Fazer revisão crítica de contratos de tokens, templates `Qwen3.5`, `FastLanguageModel` vs alternativas oficiais (se suporte mudar), peft/TRL e exportação; compatibilizar **sem alterar objetivo/modelo**.

**1. Preparar Kaggle via API oficial**

1. Verificar se `python >=3.11`, `kaggle --help` e autenticação estão funcionais; preferir `kaggle auth login` ou `KAGGLE_API_TOKEN` configurado fora do projeto. Credenciais legadas `~/.kaggle/kaggle.json` com permissão restrita são alternativa.
2. Identificar corretamente `KAGGLE_USERNAME`/owner (não pressupor que nome pessoal seja o handle). Verificar quotas com `kaggle quota` **se suportado**.
3. Gerar staging usando:

   ```bash
   python scripts/kaggle_ops.py prepare --user SEU_HANDLE_KAGGLE
   ```

   Saída em `kaggle_job/dataset/` e `kaggle_job/kernel/`; conferir `dataset_sources`, `id`, `machine_shape: NvidiaTeslaT4`, `enable_gpu`, `enable_internet`, `is_private`.
4. Criar o dataset **privado** (o ZIP do código/dados) e aguardar disponibilidade:

   ```bash
   python scripts/kaggle_ops.py upload-dataset
   kaggle datasets status SEU_HANDLE_KAGGLE/engmath-01-agent-input
   ```

5. Para primeira execução, use `--mode smoke` para configurar automaticamente uma corrida curta; `--mode train` configura o treino de 600 passos. Rodar:

   ```bash
   python scripts/kaggle_ops.py push --mode smoke --timeout 14400
   python scripts/kaggle_ops.py status
   python scripts/kaggle_ops.py logs
   ```

6. Após sucesso smoke, **subir uma nova versão** com parâmetros de treino reais. Não iniciar jobs duplicados. Se ocorrer erro, depurar a partir de **logs reais** e atualizar dependências de maneira motivada.
7. Recuperar resultados:

   ```bash
   python scripts/kaggle_ops.py download
   ```

   Conferir que `run_status.json`, `baseline_metrics.json`, `tuned_metrics.json`, `evidence.json` e `adapter.tar.gz` existem. **Não tratar arquivos ausentes como sucesso**.

**2. Métrica e comparação**

- Baseline e tuned sobre exatamente os mesmos IDs, mesmo prompt, contexto e decode determinístico.
- Métrica essencial: **`args_exact` em casos válidos**, por coluna; além de `action_accuracy`, `json_validity`, taxa de `ask_clarification` correta, `reject` e `unsafe_executions`.
- Confirme se o baseline de 100 casos é um subconjunto fixo intocado. Não usar o holdout em adaptação/early stopping.
- É permitida a geração de exemplos adicionais somente para treino/validação. Use uma suíte separada de novos briefs revisados por especialista para avaliação final independente.
- Diferença de porcentagem sempre acompanhada de `n` e intervalo estimado quando apropriado; nunca declarar “ganhou precisão” só porque caiu `loss`.

**3. GGUF e inferência**

- LoRA FP16 não é GGUF. Exportar com método suportado pelo **Qwen3.5 atual**; documentar exata versão da ferramenta e possíveis falhas.
- Criar SHA-256 do GGUF, validar carregamento em `llama.cpp`, comparar `functional_accuracy` em subset pareado (adaptador FP16 vs Q4) e medir tempo/memória. Se não houver dispositivo Android, dizer `não testado em Android`.
- Nunca liberar comandos CNC ou de fabricação sem assinatura/revisão humana.

## Respostas a falhas (recuperação com limite de custo)

| Problema | Ação mínima | Proibido |
|---|---|---|
| 401/403 autenticação | ver token/OAuth e proprietário | expor credencial em log |
| Sem GPU / quota | registrar quota, esperar disponibilidade ou solicitar ação | mudar conta / burlar quotas |
| OOM T4 | `max_length` 1536→1024, batch 1, reduzir avaliação temporariamente | fingir treino completo |
| Triton/FP16 incompatível | capturar stack e consultar docs Unsloth/Transformers v5 | forçar BF16 na T4 |
| Erro de dataset / ZIP | conferir dataset privado, path e metadados | colar dados sensíveis no kernel |
| Falha em JSON | analisar prompts e contrato; corrigir treino | mascarar falhas no parser |
| Modelo aprende outputs mas erra peças | analisar `args`/unidades e reforçar bloqueios | publicar como produção |
| Conversão GGUF falhou | preservar LoRA, documentar falha, tentar fluxo de conversão suportado | registrar Q4 concluído |

## Entregáveis finais

```
results/<run-id>/
  run_status.json
  environment.json
  baseline100.jsonl
  baseline_metrics.json
  tuned100.jsonl
  tuned_metrics.json
  adapter.tar.gz
  export_*.gguf                # somente quando gerado de fato
  sha256sums.txt
  logs.txt / link do kernel
  comparison.md
  results.json
  dataset_audit.json
  source_commit.txt
```

Além disso, atualizar `docs/RESULTS_SOL_6_2.md` com links e comando de reprodução. Nunca criar arquivos fictícios para satisfazer a árvore.

## Prompt para a sessão do Sol 6.2

> Sol 6.2, assuma controle técnico do repositório EngMath-01. Leia AGENTS.md e docs/SOL_6_2_MISSION.md, execute os testes locais e audite geração/eval. Use a **API/CLI oficial do Kaggle autenticada no meu ambiente** para publicar um dataset e um kernel privados com NvidiaTeslaT4 (T4 ×2), executar smoke e então treinamento real de Qwen3.5-2B LoRA FP16, avaliar no mesmo holdout contra o baseline, baixar pesos/relatórios, exportar GGUF Q4_K_M e validar inferência VPS/Android onde houver hardware disponível. Resolva bugs e repita somente runs necessárias dentro da quota; registre logs, configurações, versões, métricas e evidências. Não invente resultados ou hardware. Não faça mudanças públicas, apague recursos remotos ou exponha tokens. Entregue PR/commit com scripts, resultados verificáveis, link Kaggle e status GO/NO-GO para a próxima etapa. Se bloqueado por autenticação/quota, conclua tudo que for local e descreva exatamente uma ação necessária do proprietário.

## Inicialização após o clone

Gere os datasets antes da auditoria e publicação no Kaggle: `python -m engmath.generate --out data --seed 3407`. Os JSONL não são versionados. Confira os hashes no relatório de auditoria.
