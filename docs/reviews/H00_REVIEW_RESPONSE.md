# H00 — resposta à revisão adversarial
Revisor externo: Claude Opus 5.5, relatório enviado pelo proprietário, veredito NEEDS_CHANGES sobre base cfb65f5 e head d820e56. Evidência do revisor (não reexecutada pelo autor das correções): unittest 6/6, diff sem código, 9/9 blobs verificados. Não reivindicar PASS deste novo head.
| Achado | Resposta |
|---|---|
| B1 | Bootstrap H00 só docs, testes locais e revisão independente no lugar da CI ainda inexistente; dono humano coordena/aceita ADRs/merge; #4 prova sua própria CI. |
| B2 | AGENTS global neutro; missão anterior preservada em ENGMATH_01_AGENT_RULES e SOL_6_2_MISSION, apenas #9/#10. |
| B3 | ACEITO versus VALIDADO, issues de validação em cada ADR. |
| B4 | Links das issues fixados no snapshot 415a565b2ca086b962b6657b2afb209ba141cb1b; #22 e follow-ups também têm links. Não apagar branch antes do merge/revisão; usar main após integração para versões mais recentes. |
| A1/A2 | README é autoridade dos critérios originais, E2E preservado; n=100 smoke, full test e limites unilaterais propostos, implementação #25 e #10. |
| A3 | CONVENTIONS, paths canônicos, P0–P6 transversal, estados tipados. |
| M1 | Fixtures provisórias explícitas, #16 depende de #5; #24 benchmark Qwen separado de #22. |
| M2 | PR registra base/head, revisão anterior e limitações; squash recomendado, exclusivamente dono humano. |
| M3 | Referências sem resíduo de conversa; Maracatu e artigo não confirmados; commits upstream indicados pelo revisor; BEE/Portulino só ideias até licença verificável. |
| Pré-existente | Política dimensional V2 #23; README usa mesmo subset para baseline/tuned, auditoria #9. |
Todos os itens acima são respostas propostas pelo autor, pendentes de re-review. Nenhum novo treino, CI ou unittest executado nesta rodada; não há evidência de teste do novo head. H00 continua aberto.

## Rodada 2 — resposta ao delta
Parecer Opus 5.5 sobre ec612a1: NEEDS_CHANGES menor; B1/B2/A2 resolvidos, B3 no head resolvido, B4 parcial. Revisor reportou 6/6 testes, selftest offline, geração determinística, auditoria PASS, DAG sem ciclos e diff sem código. Resultados pertencem ao head revisado, não ao novo delta.
| Achado | Correção proposta |
|---|---|
| N1 | Repin das issues ao snapshot documental final da rodada 2; após squash, atualizar para main/SHA do squash antes de fechar #2. |
| N2 | #25 único dono de cálculo/testes estatísticos, paths exclusivos; #6 exclui esses paths. ADR índice/arquivo e protocolo alinhados. |
| N3 | #10 inicia após #9; #25 só bloqueia promoção se extensão aprovada explicitamente; sem aprovação, diagnóstico sem bloqueio. |
| N4 | ADR-0003 documenta decisão humana separada, gates agregados test completo, classes/stress apenas relatório, impacto quantitativo do parecer. Sem mudança automática por merge. |
| N5 | #23–#25 reescritas com escopo, paths, dependências, claim, aceite, fora de escopo e handoff. |
| Follow-ups | #23 independente de #11; #21 depende de #23; V1 não é lista de corte de fabricação; #24 consulta C5 sem assumir missão completa. Convenções e docs alinhados. |
Não houve aceite humano, merge, execução de testes ou treinamento nesta rodada de correção. Verificar delta e links antes de PASS. O notebook e a missão legada permanecem intactos; ponteiros antigos para AGENTS são roteamento, não autorização. Links upstream curtos e licenças não verificadas de materiais didáticos continuam limitações, sem copiar código.
