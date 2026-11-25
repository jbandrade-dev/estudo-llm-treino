# EngMath — laboratório de IA aplicada à engenharia

Status: roadmap de pesquisa proposto para revisão, não evidência de execução. O EngMath-01 permanece intacto, inclusive contrato e gates existentes. Nenhuma etapa posterior é condição para concluir o treino inicial.

## Objetivo e regras

Comparar aprendizado supervisionado, redes próprias, física informada e otimização com referências determinísticas. Começar com engenharia moveleira e ampliar para outros domínios somente depois de validar cada política técnica. Produção exige regras verificadas, validação independente e aprovação profissional; redes aproximadoras não autorizam fabricação. Separar erro de interpretação, erro numérico, erro de política e erro de domínio.

## Fatias independentes

| Experimento | Objetivo | Dependência | Dificuldade (1–5) |
|---|---|---|---|
| 01 | Qwen3.5-2B LoRA, texto para contrato de ferramenta | existente | 3 |
| 02 | MLP própria, matemática e aproximação | nenhuma além de fixtures | 2 |
| 03 | PINN e surrogate físico | referência física independente | 4 |
| 04 | Otimização combinatória de chapas | fixtures geométricas independentes | 4 |
| 05 | Integração e roteamento seguro | gates dos componentes utilizados | 4 |
| 06 | Transformer pequeno treinado do zero | corpus licenciado e orçamento | 4 |

As dificuldades são estimativas de planejamento, não medições. Experimentos 02–04 e 06 podem avançar em paralelo com 01, sem alterar seu contrato.

### 01 — preservar e executar
Seguir AGENTS.md (roteador geral); somente #9/#10 seguem docs/SOL_6_2_MISSION.md, docs/ENGMATH_01_AGENT_RULES.md e docs/KAGGLE_API_RUNBOOK.md. #23 trata V2 e #24 consulta C5 apenas para benchmark GGUF. Baseline, smoke, LoRA, holdout pareado, stress e GGUF reavaliado. Não mudar metas atuais. Registrar logs e hashes; não confundir smoke com treino concluído.

### 02 — MLP do zero
- Implementar primeiro forward, ReLU, perda MSE, gradientes e atualização SGD em NumPy; conferir derivadas por diferenças finitas e paridade com PyTorch. Depois implementar MLP PyTorch: entradas normalizadas, 2 camadas de 64 unidades, saída linear; comparar tamanhos 16/32/64 e baseline analítico.
- Dataset inicial: triplas de largura, espessura e divisórias para prever largura útil de vão em mm, com referência analítica independente; tarefa educacional propositalmente simples, sem vantagem produtiva presumida. Separar faixas/interpolação/extrapolação, casos de borda e geometria inválida antes da normalização; seed 3407 e manifestos.
- Segundo alvo: estimativa de deformação/consumo quando houver referência independente e justificativa de custo computacional.
- Métricas: MAE, RMSE, p95 e máximo do erro absoluto em unidade física; comparar latência e tamanho. Gate didático inicial: MAE <= 0,1 mm e máximo <= 0,5 mm no holdout dentro do domínio, limiares experimentais e não tolerâncias industriais. Extrapolação reportada separadamente; nenhuma saída aproximada substitui fórmula exata.
- CPU primeiro; opcional GPU local. Exportar ONNX somente após validar equivalência e runtime Android/VPS.

### 03 — PINN
- Problema inicial: viga Euler–Bernoulli simplesmente apoiada, seção uniforme, material elástico linear e carga distribuída constante. Usar unidades SI e adimensionalização; referência independente analítica w(x)=q*x*(L^3-2*L*x^2+x^3)/(24*E*I), com convenção de deflexão positiva e q positivo.
- PINN PyTorch com Tanh (derivada quarta), perda de resíduo E*I*w''''-q, condições w(0)=w(L)=w''(0)=w''(L)=0; comparar imposição forte das fronteiras e penalidade; monitorar cada perda separadamente.
- Comparar solução analítica, aproximação supervisionada e PINN; malhas de avaliação independentes dos pontos de colocação, erro relativo L2, máximo de deflexão, resíduos, condições de contorno, custo/latência. Gate didático proposto: erro L2 relativo <=1% em casos válidos, acompanhado de resíduos normalizados e avaliação fora do domínio. Casos sem referência confiável bloqueados.
- Não aplicar automaticamente a MDF/aglomerado: propriedades, anisotropia, fluência, apoios, carregamento e fatores de segurança exigem dados e validação de engenheiro. Não é certificação estrutural.

### 04 — otimização
- Retângulos, chapas, kerf, bordas, orientação do veio, rotação permitida e restrição guilhotinada explícitos por fixture.
- Baselines first-fit decreasing, heurística guilhotinada e CP-SAT/solver exato para instâncias pequenas com formulação coerente; depois testar heurística aprendida somente se houver ganho mensurável.
- Métricas: validade geométrica (zero sobreposição/violação em todos os casos aceitos), chapas, desperdício, gap de otimalidade quando disponível, p95 tempo e timeout. Comparar no mesmo conjunto e orçamento de tempo. Validador geométrico independente e fallback factível. Não usar apenas área total como prova de viabilidade.

### 05 — integração
- Preservar ação/tool allowlist do 01; criar contratos versionados para cada nova ferramenta, unidades e domínio suportado.
- Roteador: fórmula exata quando existe; solver para otimização; surrogate somente quando validado e economicamente justificável; PINN experimental isolada. Rejeitar fora do domínio, não inventar valores.
- Validação independente, rastreabilidade de versão/entrada/saída e revisão profissional. Testes E2E, adversariais, falha de runtime e rollback; zero execução inválida aceita nos testes como gate, não garantia de ausência de falhas futuras.
- Benchmark em VPS CPU e Android reais: RAM pico, latência p50/p95, tamanho, energia quando mensurável, erros após quantização.

### 06 — Transformer próprio (linha educacional)
- Treinar tokenizer e decoder causal pequeno em PyTorch, implementando atenção causal, embeddings, blocos, normalização e loss; testar máscaras e ausência de vazamento. Comparar modelo de 5–30M parâmetros (faixa inicial experimental) e baselines simples; aumentar escala somente após perfil de memória/tempo.
- Corpus PT-BR licenciado, manifesto de origem/licença, deduplicação, separação por documento, avaliação de contaminação, sem dados pessoais desnecessários. Corpus técnico sintético versionado à parte. Comparar perplexidade/bits por byte no mesmo corpus de teste, extração de argumentos, validade JSON, tamanho, RAM e tokens/s; não confundir qualidade linguística com precisão matemática.
- CPU para smoke, GPU local 6 GB ou Kaggle T4 conforme medição; checkpoints retomáveis, limite de quota, seed e dependências fixadas. Não usar modelos externos como professor sem verificar termos de uso. Referências em RESEARCH_REFERENCES.md; nenhuma substituição do Qwen antes da comparação.

## Organização sugerida (novos arquivos, não mover 01)
- experiments/02-mlp/, 03-pinn/, 04-optimization/, 05-hybrid/, 06-transformer/: README, configs, src, tests, manifests, resultados.
- Dependências isoladas por experimento; sem grandes pesos/datasets no Git; artefatos privados quando necessários e hashes.
- Cada agente abre branch/worktree, implementa uma fatia, executa testes, registra comandos, ambiente, métricas reais e limitações. Revisão independente valida a referência e o split antes de autorizar integração.
- Convenções de status e paths: [CONVENTIONS.md](CONVENTIONS.md). Sem números inventados.

## Próxima execução
Prioridade 1: concluir EngMath-01. Em paralelo, implementar 02 com testes de gradiente e baseline exato, e preparar 06 em escala pequena para aprendizado de arquitetura. 03 e 04 podem ser iniciados por agentes separados com referência e fixtures aprovadas. 05 apenas após gates. Nenhuma rede nova está implementada por este documento.
