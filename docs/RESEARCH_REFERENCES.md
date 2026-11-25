# Referências de pesquisa — modelos brasileiros e reprodução

## Referência principal provável: Manacá (LNCC × NII/LLM-jp)

- [Modelo base, código e documentação](https://github.com/Instituto-IA-LNCC/manaca-1b-base)
- [Ajuste de instruções](https://github.com/Instituto-IA-LNCC/manaca-1b-instruct-2)
- [Artigo](https://arxiv.org/abs/2608.30114)
- [Pesos](https://huggingface.co/AIInstituteLNCC/manaca-1b-base)

O README consultado declara 1,72B parâmetros, decoder causal, 24 camadas, GQA, RoPE, RMSNorm, SwiGLU, SentencePiece unigram 64k e pré-treino Megatron-LM com 41,9B tokens processados. Relata duas GPUs Ampere de 24 GB em BF16. Não reproduzimos seus resultados; não presumir que o treino cabe em T4 ou 6 GB. Código/documentação/artefatos têm condições de licença que devem ser verificadas individualmente antes de copiar.

### Transferência ao EngMath
| Referência | Ação proposta | Evidência exigida |
|---|---|---|
| corpus/README.md e reports/corpora-survey/ | manifesto, licenças, amostragem, limpeza, deduplicação, separação por documento | hashes e contagens por split |
| docs/environment/setup-guide-docker-pt.md e Makefile | fases separadas e ambientes fixados; adaptar para notebook Kaggle sem depender de Docker-in-Docker | smoke reproduzível e versões reais |
| models/README.md e scripts/ckpt_converter/ | registrar arquitetura, tokenizer, precisão, checkpoints e conversão; adaptar a escala 5–30M | testes unitários e paridade após conversão |
| docs/training/ | registrar loss, tokens, steps, throughput, RAM/VRAM, NaNs, checkpoint e orçamento | logs brutos e gráfico gerado dos logs |
| docs/evaluation/ e scripts/eval/ | avaliação pareada, mesmos IDs, intervalos de confiança e comparação de versões | baseline, resultados e falhas por caso |
| manaca-1b-instruct-2 | estudar separação de pré-treino e SFT, avaliação e alinhamento | desenho experimental e verificação de licença |

O EngMath-01 continua em Qwen. No EngMath-06, construir um Transformer pequeno do zero e usar o Manacá como referência metodológica; opcionalmente comparar o checkpoint base/instruct como modelo concorrente, se compatível com o runtime e a licença. Não copiar corpus de bilhões de tokens nem arquitetura inteira para a T4. Fixar revisão dos upstreams antes de implementar.

## Alternativa de nome semelhante: Maracatu AI
- [Model card 20M](https://huggingface.co/maracatu-labs/maracatu-20m)
- [Model card 80M](https://huggingface.co/maracatu-labs/maracatu-80m)
- [Código indicado pelos autores](https://github.com/maracatu-ai/maracatu)

A model card 20M descreve 17M parâmetros treinados do zero sobre Wikipédia em português; a referência pode ser útil ao EngMath-06 pela escala. A tentativa de ler o README GitHub retornou 404 pelo conector; não tratar código ou documentação completa como auditados. Confirmar acesso, licença e revisão antes de reutilizar. O nome lembrado pelo usuário foi aproximado; Manacá e Maracatu são projetos distintos.

## Gate para o agente
Produzir uma matriz fonte/arquivo/revisão/licença/ideia/teste, propor adaptações mínimas, executar smoke com limite de orçamento, validar independência dos splits e não declarar treino concluído sem artefatos verificáveis. Estas são referências de planejamento, não resultados nem código de terceiros incorporado.
