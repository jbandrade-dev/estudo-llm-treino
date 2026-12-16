# ADR-0007 — Política dimensional PANEL_MDF_V2
Status: ACEITO — decisão de jbandrade-dev em 2026-12-16 (cartão de decisão no projeto: "Aceitar 0,5 mm e fazer merge"), após revisão independente R2 PASS no PR #49. Resolução de 0,5 mm e sobras à esquerda aceitas. VALIDADO ainda exige revisão de especialista e #21. Número 0007 tomado como o próximo livre no CLAIM da #23.

Contexto: PANEL_MDF_V1 (`engmath/engine.py`) devolve cotas decimais exatas (ex.: 1000 mm, MDF 18, 2 divisórias dá vão de 309,333… mm), sem resolução, arredondamento, tolerância nem regra de sobras. Uma lista de corte precisa de cotas representáveis na serra e de somas que fechem com a medida externa. A V1 é contrato de #9/#10 e não pode mudar (ADR-0002, AGENTS.md).

Decisão (versionada em `engmath/policies/panel_mdf_v2.py`, `POLICY_VERSION = "PANEL_MDF_V2"`):
1. Resolução: toda cota de entrada e de saída é múltiplo inteiro de 0,5 mm. Entrada fora da grade é rejeitada (ValidationError), nunca arredondada em silêncio.
2. Arredondamento: divisões iguais (vãos entre divisórias, folhas de porta) não arredondam peça a peça. O total vira unidades de 0,5 mm e é dividido em aritmética inteira; a soma das partes é igual ao total, sem erro acumulado.
3. Sobras: as unidades que sobram (menos que o número de partes) vão uma a uma para as primeiras partes da esquerda. As partes diferem no máximo 0,5 mm e cada uma fica a no máximo 0,5 mm do valor exato da V1.
4. Tolerância: ±0,5 mm declarada para todas as cotas nominais (`tolerance_mm` no topo da saída), informativa. Não substitui verificação profissional.
5. Demais regras construtivas iguais à V1 (faixas, folga de prateleira de 2 mm por lado, recuo de 20 mm, fundo aplicado, portas sobrepostas). Prateleiras e portas de medidas diferentes saem em linhas separadas.
6. A V1 continua disponível e inalterada; a V2 só importa `validate`, `dec`, `number` e `money` dela.

Alternativas: (a) arredondar cada vão para o meio-milímetro mais próximo, rejeitada porque a soma deixa de fechar com a largura externa; (b) resolução de 1 mm, rejeitada por enquanto por dobrar o desvio máximo sem ganho prático com serras que leem 0,1 mm (fica aberta para o especialista); (c) sobras centralizadas/simétricas, adiada: regra mais estética, porém mais difícil de auditar; a regra da esquerda é determinística e tem oráculo fechado `ceil((U - i)/n)`.

Consequências: cotas auditáveis e somas exatas; entradas como 1000,3 mm passam na V1 e são recusadas na V2; #21 pode consumir a V2 sem tocar a V1. Nenhuma saída autoriza fabricação.

Critério de VALIDADO: testes com oráculo independente (frações, fórmula fechada) e invariantes em grade de casos, teste de mutação, revisão independente e revisão de especialista em marcenaria. Validação posterior: #23 (este PR) e #21 (integração do roteador).
