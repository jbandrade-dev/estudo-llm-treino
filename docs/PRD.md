# PRD — EngMath v0.1
## Usuários e proposta
Pesquisador/desenvolvedor individual assistido por LLMs; futuramente profissional de engenharia moveleira. Interface em PT-BR; interpretação de briefing, validação de cotas, lista de peças e custos auditáveis, recusas explícitas. Laboratório permite executar, comparar e reproduzir redes pequenas.
## Requisitos
R1 preservar contrato calculate/ask_clarification/reject e Decimal do 01. R2 validar antes de executar, confirmação de cotas e revisão profissional antes de fabricação. R3 treinar MLP e Transformer próprios, avaliar PINN e otimização contra referências independentes. R4 cada execução tem id, revisão, dataset, config, logs, métricas e hashes. R5 distribuir issues independentes entre LLMs, sem estado exclusivo de conversa. R6 exportar artefatos aprovados com teste de paridade e benchmark real em VPS/Android. R7 dados privados e limites de recursos; não gastar sem autorização. R8 explicar limitações e rejeitar fora do domínio.
## Não objetivos
LLM fazendo aritmética final; CAD executivo; certificação estrutural; substituir o Qwen sem comparação; reconstruir o AIOS; plataforma ML pesada antes de provar experimentos.
## Aceite
01: gates existentes no README. 02–06: protocolo de avaliação e roadmap; laboratório utilizável quando um agente diferente reproduz uma corrida CPU a partir de issue, commit e manifesto e revisor verifica os resultados. Piloto de engenharia exige teste E2E de segurança e aprovação humana. Nenhum resultado ou prazo presumido.
