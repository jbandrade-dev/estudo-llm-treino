# EngMath — laboratório de IA aplicada à engenharia

O EngMath-01 permanece o primeiro experimento executável. O laboratório passa a prever linhas independentes de MLP, PINN, otimização combinatória, integração híbrida e Transformer próprio treinado do zero. As novas linhas são planejamento, não implementações ou resultados.

- [Roadmap de pesquisa, fatias, métricas e gates](docs/ENGMATH_RESEARCH_ROADMAP.md)
- [Referências brasileiras: Manacá e Maracatu](docs/RESEARCH_REFERENCES.md)
- [REDD — documentação mestre](docs/REDD.md)
- [Harness e regras de distribuição](docs/HARNESS_SPEC.md)
- [ADRs](docs/adr/README.md)
- [Backlog e issues executáveis](docs/BACKLOG.md)
- [Estudo dos upstreams](docs/UPSTREAM_STUDY.md)

---

## EngMath-01 — engenharia moveleira, modelo real pequeno (Qwen3.5-2B)

## Inicialização após clonar (obrigatória)

Os arquivos `data/*.jsonl` são **sintéticos e reproduzíveis** e não são versionados. Antes da auditoria ou Kaggle:

```bash
python -m engmath.generate --out data --seed 3407
python -m unittest discover -s tests -v
python scripts/audit_dataset.py --out docs/data_audit_local.json
python scripts/kaggle_ops.py selftest
```

**O treino ainda não foi executado.** Consulte `docs/RESULTS_SOL_6_2.md` para evidências e pendências. Mantenha o GitHub e os recursos Kaggle privados.


> **Atualização: missão para agente Sol 6.2 via API do Kaggle.** Para executar o treino remotamente, leia primeiro [`AGENTS.md`](AGENTS.md), [`docs/SOL_6_2_MISSION.md`](docs/SOL_6_2_MISSION.md) e [`docs/KAGGLE_API_RUNBOOK.md`](docs/KAGGLE_API_RUNBOOK.md). Incluídos `scripts/kaggle_ops.py`, `scripts/verify_artifacts.py` e notebook headless `notebooks/engmath_agent_api.ipynb`. **O treinamento não foi executado nem as métricas de GPU medidas nesta entrega.**

### Começo rápido para o Sol 6.2 (Kaggle API)

```bash
python -m pip install --upgrade kaggle
# Autenticar FORA do projeto: kaggle auth login (ou configurar KAGGLE_API_TOKEN)
python scripts/kaggle_ops.py selftest
python scripts/audit_dataset.py --out docs/data_audit_local.json
python scripts/kaggle_ops.py prepare --user SEU_HANDLE_KAGGLE
python scripts/kaggle_ops.py upload-dataset
kaggle datasets status SEU_HANDLE_KAGGLE/engmath-01-agent-input
python scripts/kaggle_ops.py push --mode smoke --timeout 14400
python scripts/kaggle_ops.py status
python scripts/kaggle_ops.py logs
python scripts/kaggle_ops.py download
# Após smoke com evidência e quota suficiente:
python scripts/kaggle_ops.py push --mode train --steps 600 --timeout 43200
python scripts/kaggle_ops.py status
python scripts/kaggle_ops.py download
```

O `prepare` funciona offline. **Upload e push exigem acesso Kaggle autorizado**; `push` inicia uma execução de GPU real. Nenhuma credencial deve ser colocada dentro do ZIP. Smoke não constitui treinamento aprovado.

## O que é

Experimento de **fine-tuning LoRA FP16** para um `Qwen3.5-2B`, que interpreta
briefings técnicos em português e transforma em uma **chamada de ferramenta
estruturada**. Um motor `Decimal` produz uma lista de corte e estimativa de
consumo/custo auditáveis. A LLM **não** é autorizada a produzir medidas finais,
sem execução e validação do motor matemático.

**Alvo de produção:** 2B GGUF Q4_K_M em VPS CPU ou Android via llama.cpp.
**Treino:** Kaggle GPU T4 x2 (usar apenas GPU 0 na primeira execução).
**Desktop:** RTX 3070 com 6 GB efetivamente disponíveis conforme informado;
inferência e testes locais; treinamento full FP16 pode não caber.

## Escopo *real* da primeira iteração

- Dois métodos de montagem `entre_laterais` e `tampo_sobre_laterais`.
- Cálculo de laterais, tampos, bases, divisórias, prateleiras por vão,
  fundo aplicado e portas sobrepostas com gaps.
- Quantitativo de peças, área de painel principal e fundo e metragem de fita.
- Cotação preliminar de matéria-prima, margem de desperdício contratada.
- Respostas `ask_clarification` para parâmetros faltantes;
  `reject` para geometria fora da política; chamada `calculate` quando completa.

**Limites críticos:** não gera plano otimizado de corte de chapas, compensação
por fita, kerf, furação, fixação, ferragens, validação estrutural ou projeto
executivo. Regras são uma **política experimental**, não normativas ou padrão
universal de marcenaria. Antes de fabricar, envolver revisão de especialista.

## Como executar a parte verificável sem GPU

```bash
cd engmath_01
python -m unittest discover -s tests -v
python -m engmath.generate --out data --train 4500 --val 500 --test 1200 --stress 300
python - <<'PY'
from engmath.engine import calculate_cabinet
from tests.test_engine import SPEC
import json
print(json.dumps(calculate_cabinet(SPEC),ensure_ascii=False,indent=2))
PY
```

## Fluxo no Kaggle (treinamento de verdade)

1. Criar Notebook Kaggle com **GPU T4 x2** e Internet ativada (para modelos).
2. Enviar este projeto como Dataset/arquivo para o notebook, descompactar
   em `/kaggle/working/engmath_01` e abrir o diretório (`%cd`).
3. Instalar as dependências da versão atual do Unsloth (células no notebook).
   **Transformers v5** é exigido para a família Qwen3.5. A T4 é FP16, não BF16.
4. Gerar o dataset; auditar 30 exemplos e o motor.
5. Medir **baseline** antes de treinar em 100 exemplos do conjunto TEST:

```bash
head -n 100 data/test.jsonl > data/test100.jsonl
python predict_kaggle.py --model unsloth/Qwen3.5-2B --split data/test100.jsonl --limit 0 --out baseline.jsonl
python -m engmath.evaluate --gold data/test100.jsonl --pred baseline.jsonl --out baseline_metrics.json
```

Observe: o avaliador conta linhas ausentes como falhas; para taxa completa,
execute inferência com `--limit 0`. O subset de 100 é smoke/regressão, não comprova gates de promoção.
Para avaliar exatamente os primeiros 100 casos, crie um subset `head -n 100 data/test.jsonl > data/test100.jsonl`.

6. Fine-tuning **LoRA FP16** (inicialmente use 300 passos para testar pipeline;
   600+ para primeiro ciclo real; ajuste conforme métricas e cotas):

```bash
python train_kaggle.py --max-steps 600 --output /kaggle/working/engmath_adapter
```

7. Comparação pareada no mesmo holdout:

```bash
python predict_kaggle.py --model /kaggle/working/engmath_adapter --split data/test100.jsonl --limit 0 --out tuned100.jsonl
python -m engmath.evaluate --gold data/test100.jsonl --pred tuned100.jsonl --out tuned_metrics.json
```

8. Exportação para produção:

```bash
python export_gguf_kaggle.py --adapter /kaggle/working/engmath_adapter
```

Exportação depende da versão do conversor GGUF de Qwen3.5; **valide** a
compatibilidade, sem presumir que todo build/quantizador suporte o modelo.
Baixe e **reavalie** o GGUF: a quantização pode alterar extrações estruturadas.

## Como servir em VPS (depois da exportação)

```bash
llama-server -m ./seu-engmath-q4_k_m.gguf -c 2048 -ngl 0 --host 127.0.0.1 --port 8080
```

Não exponha o servidor diretamente à Internet. Mantenha um BFF/API que
1) exige JSON seguindo o contrato de saída, 2) valida a estrutura e os campos
com allowlist, 3) solicita confirmação humana das cotas reconhecidas, e só
4) executa `engmath.engine.calculate_cabinet()`. Opcional: constrained decoding
com esquema JSON no llama.cpp (além de validação no servidor).

Em Android, o mesmo GGUF pode ser executado em builds compatíveis de llama.cpp
ou runtime equivalente; o desempenho e memória dependerão do aparelho, tamanho
de contexto, disponibilidade de RAM e arquitetura nativa.

## Esquema de treinamento/serving

Entrada: texto livre em português com cotas, montagem, número de componentes,
folgas e preços. Saída da LLM é **um dos três JSONs**:

- `{"action":"calculate","tool":"cabinet_cutlist_v1","args":{...}}`
- `{"action":"ask_clarification","missing_fields":["..." ]}`
- `{"action":"reject","code":"GEOMETRY_INVALID"}`

`engmath.generate.SYSTEM` é o prompt de sistema único do treino e da inferência.

## Critérios de avanço propostos (a serem medidos, NÃO resultados)

- JSON válido >= 99,5%, após suporte a geração restrita por JSON schema.
- Exatidão da seleção de ação >= 99% em holdout.
- Exatidão dos parâmetros >= 98% em casos completos.
- Equivalência funcional >= 98% no holdout, incluindo medidas fora de múltiplos de 10.
- **0 erros executados silenciosamente**, sob gate humano de confirmação de
  parâmetros e validador determinístico, testado em fluxos end-to-end.
- Meta p95 de latência a ser fixada após benchmark em VPS e Android reais;
  não inventar tokens/s nem prometer tempos de inferência.

Se o modelo não atingir os limites, **não o habilite a produzir instruções
executáveis de fabricação**. Registre erros por categoria e treine novamente
com novos dados cobrindo esses erros. Verifique out-of-domain e mudanças de
política construtiva com testes de regressão.

## Arquitetura

```
Web/Android/WhatsApp (texto)
         |
         v
BFF seguro -> LLM Qwen3.5-2B Q4 (JSON de ação/args)
         |               |
         |               +--> precisa_esclarecimento / rejeição
         v
Schema + limites / autenticação / aprovação de cotas
         v
Motor Decimal / política PANEL_MDF_V1 (versionada)
         v
BOM + custo + avisos + registro de auditoria
         v
Aprovação humana / sistema de engenharia moveleira
```

O modelo nunca deve ter acesso direto à execução arbitrária de Python.
Cálculos não são executados dentro do texto gerado.

## Fontes primárias

- Qwen3.5 2B: https://huggingface.co/Qwen/Qwen3.5-2B
- Guia Unsloth Qwen3.5: https://unsloth.ai/docs/models/qwen3.5/fine-tune
- HF TRL SFT: https://huggingface.co/docs/trl/sft_trainer
- Conversão GGUF: https://unsloth.ai/docs/basics/inference-and-deployment/saving-to-gguf
- Runtime llama.cpp: https://github.com/ggml-org/llama.cpp
- Kaggle: https://www.kaggle.com/docs/notebooks

## Reprodutibilidade

`seed=3407`; políticas nomeadas e versionadas; train/val com templates distintos
de test/stress. Dataset sintético precisa de auditoria humana antes de treinar
um modelo comercial; o motor de referência é independente do texto gerado.
Cuidado: conjuntos sintetizados podem apresentar lacunas e vieses; testar
briefings reais desidentificados sob consentimento e controle de privacidade.
