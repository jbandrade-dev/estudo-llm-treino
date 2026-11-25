# Research Spec
Pré-registrar hipótese, alternativa nula, métrica primária, baseline, split, orçamento, método, regra de parada e possíveis confundidores na issue antes de executar.
| ID | Hipótese | Comparador | Resultado que refuta |
|---|---|---|---|
| 01 | LoRA melhora extração técnica | Qwen base + mesmo prompt/schema | não melhora equivalência pareada ou piora segurança |
| 02 | MLP aprende função dimensional | fórmula independente | erro fora do limite; sem vantagem de custo |
| 03 | PINN aproxima solução física simples | Euler–Bernoulli analítico e MLP supervisionada | resíduo/contorno/erro acima do gate |
| 04 | heurística melhora aproveitamento sob restrições | first-fit, guilhotina, solver pequeno | solução inválida ou sem ganho no orçamento |
| 05 | roteador híbrido melhora utilidade sem reduzir segurança | motor exato/roteamento simples | execução inválida aceita ou regressão |
| 06 | Transformer próprio aprende PT-BR em escala pequena | unigram/bigram, arquitetura pequena e modelos externos opcionais | ausência de melhora contra baseline no holdout |
Ablations: um fator por corrida quando possível; três seeds para conclusões comparativas quando orçamento comporta, caso contrário resultado exploratório. Fixar hipóteses antes de abrir holdout; falha de instrumento invalida conclusões e mantém histórico. Não otimizar sobre test/stress. Revisão humana de física e política.
