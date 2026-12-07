# 02-mlp / PyTorch — notas (issue #12, 02B)

Status: experimento didático em CPU sobre as fixtures **provisórias** da #11. A fórmula analítica (`../numpy/span_reference.py`) continua sendo a referência; nenhuma saída da rede a substitui.

## Arquivos
- `mlp_common.py` — só NumPy: carrega as fixtures da #11 (e confere o alvo contra a fórmula), normalizador ajustado só no treino, métricas (MAE, RMSE, p95, máx em mm), gate didático, regra de seleção, replay NumPy dos pesos e `validate_report`.
- `mlp_torch.py` — MLP PyTorch (ReLU nas ocultas, saída linear, float64, CPU), treino Adam full-batch com decaimento cosseno, teto de tempo, latência.
- `run_grid.py` — roda o grid e grava `../reports/02b_torch_report.json` e `.md`.
- Testes: `tests/test_mlp_torch.py`.

## Protocolo (fixado antes de olhar o holdout)
- Grid: largura oculta 16/32/64 com 2 camadas, normalização `standard` (z-score de entradas e alvo) ou `none`, seeds 3407/3408/3409. Adam lr 1e-2, 20 000 passos, cosseno até lr·1e-3.
- Treino só com `train` (400). O normalizador é ajustado só em `train`.
- Seleção: menor MAE na `val`; desempate por largura menor, `standard` antes de `none`, seed menor. Holdout e extrapolação nunca entram.
- Gate didático: no holdout dentro do domínio, MAE ≤ 0,1 mm e máx ≤ 0,5 mm para a corrida selecionada. Extrapolação (largura > 1200 mm) é reportada à parte, fora do gate.
- Predição não finita conta como falha (não sai do denominador).
- Teto: 120 s por corrida e 900 s no total (orçamento CPU smoke ≤ 15 min). Sem GPU.

## Verificação sem torch
O CI não tem torch. `validate_report` recalcula toda métrica a partir das predições guardadas e da fórmula, confere a seleção, o gate, o hash das fixtures, que o normalizador é o ajuste só no treino e que os pesos guardados da corrida selecionada reproduzem as predições dela (replay NumPy). Os testes que precisam de torch (paridade com o MLP NumPy da #11, determinismo, treino que não lê splits de avaliação, smoke do grid) são pulados sem torch.

## Cuidado com nomes
Este diretório se chama `torch` e o da #11 se chama `numpy`. Nunca criar `__init__.py` neles e nunca importar com `experiments/02-mlp` à frente do pacote real. Sem torch instalado, `import torch` com `experiments/02-mlp` no `sys.path` acha este diretório como namespace vazio; por isso a detecção usa `find_spec(...).origin` e `hasattr(torch, "nn")`.

## Reproduzir
```
python -m unittest discover -s experiments/02-mlp/torch/tests -v
python experiments/02-mlp/torch/run_grid.py --out experiments/02-mlp/reports
```
A latência depende da máquina e é só diagnóstico. Export (ONNX etc.) não foi feito: é opcional e só depois de paridade com runtime alvo.
