# 02-mlp / NumPy — notas didáticas (issue #11)

Status: implementação educacional, fixtures **provisórias** locais (sem manifesto interoperável até #3/#5). Não autoriza fabricação nem substitui a fórmula exata.

## Arquivos
- `mlp_numpy.py` — MLP do zero: forward, ReLU, MSE, backward, SGD, gradiente numérico.
- `span_reference.py` — referência analítica independente: `vão = (W − (n+2)·t) / (n+1)`, sem arredondamento (política em #23). Rejeita geometria inválida.
- `make_fixtures.py` — gera `fixtures.json` (seed 3407): train/val/holdout dentro do domínio (triplas disjuntas), extrapolação separada, bordas e inválidos. Não é gravado no repositório.
- Testes: `../tests/numpy/test_mlp_numpy.py`.

## Matemática
Camada: `z = a·W + b`; ocultas `a = max(z, 0)`; saída linear. Perda `L = mean((ŷ−y)²)` sobre todos os N·out elementos, logo `∂L/∂ŷ = 2(ŷ−y)/(N·out)`.
Retropropagação: `δ_saída = ∂L/∂ŷ`; `dW_i = a_iᵀ·δ_i`, `db_i = Σ_N δ_i`; `δ_{i-1} = (δ_i·W_iᵀ) ⊙ 1[z_{i-1} > 0]`. ReLU'(0) := 0 (subgradiente); a checagem por diferenças finitas pode divergir exatamente em um ponto de dobra.
SGD: `θ ← θ − lr·∇θ`. Inicialização He. `sgd_step` é atômico: valida gradientes e o resultado candidato (inclusive overflow para ±inf) antes de alterar qualquer parâmetro. `fit` valida `x`/`y` inteiros antes do primeiro passo; `loss_and_grads` também rejeita `y` não finito.

## Fixtures
As bordas (`edge_cases`) são reservadas antes dos sorteios, portanto ficam disjuntas de todos os splits para quaisquer contagens (`build(n_train=..., ...)`, inteiros ≥ 0). A extrapolação varia só a largura (`W > 1200`); espessura e divisórias seguem a mesma malha do domínio.

## Notas de uso
- Normalização (entradas/alvo) não faz parte desta fatia; quando feita, ajustar só no treino. Holdout nunca entra em treino/seleção.
- O diretório se chama `numpy`: nunca colocar `experiments/02-mlp` em `sys.path` (sombrearia o pacote real). Os testes adicionam apenas o diretório `numpy/`.
- Alvo analítico não arredondado; limiares do roadmap (MAE ≤ 0,1 mm etc.) são didáticos e pertencem à fatia PyTorch/avaliação, não verificados aqui.

## Reproduzir
```
python -m unittest discover -s experiments/02-mlp/tests/numpy -v
python experiments/02-mlp/numpy/make_fixtures.py <dir_fora_do_repo>
```
