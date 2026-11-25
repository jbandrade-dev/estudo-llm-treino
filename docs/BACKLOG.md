# Backlog — mapa de navegação
As issues reais são a fonte de verdade; este índice não contém estado editável. Atualizar dependências nas issues e, se necessário, neste mapa em PR. Todas estão abertas na criação; H00 é o único bootstrap inicial. [Lista de issues](https://github.com/jbandrade-dev/estudo-llm-treino/issues).

| ID | Issue | Dependências diretas | Fatia |
|---|---|---|---|
| H00 | [#2](https://github.com/jbandrade-dev/estudo-llm-treino/issues/2) | — | Revisão e bootstrap |
| H01 | [#3](https://github.com/jbandrade-dev/estudo-llm-treino/issues/3) | #2 | Schemas |
| H02 | [#4](https://github.com/jbandrade-dev/estudo-llm-treino/issues/4) | #2 | CI CPU |
| D01 | [#5](https://github.com/jbandrade-dev/estudo-llm-treino/issues/5) | #3 | Dados |
| E01 | [#6](https://github.com/jbandrade-dev/estudo-llm-treino/issues/6) | #3 | Guardas/eval |
| H03 | [#7](https://github.com/jbandrade-dev/estudo-llm-treino/issues/7) | #3 | Harness CLI |
| I01 | [#8](https://github.com/jbandrade-dev/estudo-llm-treino/issues/8) | #3 | Compute/checkpoints |
| 01A | [#9](https://github.com/jbandrade-dev/estudo-llm-treino/issues/9) | #5 #6 #8 | Qwen audit/baseline/smoke |
| 01B | [#10](https://github.com/jbandrade-dev/estudo-llm-treino/issues/10) | #9 | LoRA/GGUF |
| 02A | [#11](https://github.com/jbandrade-dev/estudo-llm-treino/issues/11) | #2 | MLP NumPy |
| 02B | [#12](https://github.com/jbandrade-dev/estudo-llm-treino/issues/12) | #11 #5 #6 | MLP PyTorch |
| 03A | [#13](https://github.com/jbandrade-dev/estudo-llm-treino/issues/13) | #2 | Oráculo físico |
| 03B | [#14](https://github.com/jbandrade-dev/estudo-llm-treino/issues/14) | #13 #5 #6 | PINN |
| 04A | [#15](https://github.com/jbandrade-dev/estudo-llm-treino/issues/15) | #2 | Validador nesting |
| 04B | [#16](https://github.com/jbandrade-dev/estudo-llm-treino/issues/16) | #15 #6 #5 | Solvers |
| 06A | [#17](https://github.com/jbandrade-dev/estudo-llm-treino/issues/17) | #5 | Corpus/tokenizer |
| 06B | [#18](https://github.com/jbandrade-dev/estudo-llm-treino/issues/18) | #6 | Transformer |
| 06C | [#19](https://github.com/jbandrade-dev/estudo-llm-treino/issues/19) | #17 #18 #8 | Pré-treino |
| 06D | [#20](https://github.com/jbandrade-dev/estudo-llm-treino/issues/20) | #19 | SFT |
| 05A | [#21](https://github.com/jbandrade-dev/estudo-llm-treino/issues/21) | #10 #12 #14 #16 #23 | Integração |
| R01 | [#22](https://github.com/jbandrade-dev/estudo-llm-treino/issues/22) | #21 #20 #7 #4 #24 | Relatório final/reprodução |

## Distribuição
Após #2: cinco trilhas paralelas #3 (contratos), #4 (CI), #11 (MLP), #13 (física), #15 (nesting). Após #3: #5 dados, #6 avaliador, #7 harness, #8 compute, em worktrees separados. #17 e #18 podem avançar em paralelo quando suas dependências fecharem. GPU única por vez até lease validado; priorizar #9/#10 e não bloquear CPU. #21 integra componentes elegíveis, preserva fallback; resultados negativos podem concluir pesquisa sem promover modelo. #22 é revisão final. Não aguardar harness CLI para iniciar fatias já desbloqueadas.


## Follow-ups da revisão H00
| ID | Issue | Dependências diretas | Fatia |
|---|---|---|---|
| 01C | [#23](https://github.com/jbandrade-dev/estudo-llm-treino/issues/23) | #2 #9 | Política dimensional V2 |
| 01D | [#24](https://github.com/jbandrade-dev/estudo-llm-treino/issues/24) | #10 #4 | Benchmark Qwen independente |
| E02 | [#25](https://github.com/jbandrade-dev/estudo-llm-treino/issues/25) | #6 | Gate estatístico |

#11/#13/#15 usam fixtures provisórias, conforme CONVENTIONS; #22 consolida #24 e demais linhas. #25 depende de #6 e é diagnóstico até aprovação explícita da extensão estatística pelo dono no ADR-0003; não é dependência de início/treino de #10. Se aprovada, bloqueia somente promoção de #10 até #25 concluída e gate satisfeito. #9 permanece smoke. #23 não depende da linha didática; #21 depende de #23 para a política dimensional, nunca apresenta V1 como lista de corte de fabricação.