# Experimento 03 (PINN) — Oráculo Analítico Euler–Bernoulli e Fixtures Provisórias

Escopo exclusivo da **Issue #13** (`experiments/03-pinn/reference/`), implementado apenas com biblioteca padrão Python (CPU-only, sem dependências externas).

> **Aviso de escopo e segurança (obrigatório)**
> - **Não aplicar a MDF, aglomerado, compensado ou derivados de madeira:** esses materiais possuem anisotropia/ortotropia, fluência (*creep*), sensibilidade à umidade e ligações moveleiras não ideais, exigindo ensaios empíricos e avaliação de engenheiro habilitado.
> - **Não constitui certificação estrutural nem autorização de fabricação.**
> - **Fixtures locais provisórias (`PROVISIONAL_LOCAL_ONLY`):** conforme `docs/CONVENTIONS.md`, o arquivo `data/provisional_beam_cases.json` usa formato provisório próprio até os contratos `#3`/`#5` e **não** é um manifesto interoperável.

## Formulação Física e Convenção de Sinais (SI)

Problema de referência: viga prismática Euler–Bernoulli simplesmente apoiada em $x \in [0, L]$ sob carga distribuída constante $q$:

$$E I \, w''''(x) = q, \quad x \in (0, L)$$

Condições de contorno:

$$w(0) = w(L) = 0, \qquad w''(0) = w''(L) = 0 \;\; (\iff M(0) = M(L) = 0)$$

Convenção (conforme `docs/ENGMATH_RESEARCH_ROADMAP.md`, seção 03):
- Unidades estritamente SI: $x, L, w \text{ [m]}$, $E \text{ [Pa]}$, $I \text{ [m}^4\text{]}$, $q \text{ [N/m]}$, $M \text{ [N}\cdot\text{m]}$, $V \text{ [N]}$.
- Carga $q > 0$ para baixo; deflexão $w(x) > 0$ para baixo.
- Momento fletor $M(x) = -EI w''(x)$ e esforço cortante $V(x) = -EI w'''(x)$.

Solução analítica fechada:

$$w(x) = \frac{q \, x \, (L^3 - 2 L x^2 + x^3)}{24 E I} = \frac{q \, x (L - x)(L^2 + x(L - x))}{24 E I}$$

Adimensionalização ($\xi = x/L \in [0, 1]$, escala $W_0 = q L^4 / (EI)$):

$$\hat{w}(\xi) = \frac{w(L\xi)}{W_0} = \frac{1}{24}\xi(1 - 2\xi^2 + \xi^3), \qquad \hat{w}''''(\xi) = 1$$

## Hipóteses Físicas Declaradas (`hypotheses.py`)

| ID | Hipótese | Critério / Bloqueio |
|---|---|---|
| `EB-H1` | Viga esbelta (cinemática Euler–Bernoulli, sem cisalhamento Timoshenko) | $L/h \ge 10$ quando $h$ é informado; abaixo disso retorna `BLOCKED` |
| `EB-H2` | Pequenas deflexões e pequenas rotações | $\max|w|/L \le 0{,}01$ e $\max|w'| \le 0{,}05\text{ rad}$ |
| `EB-H3` | Material elástico linear, homogêneo e isotrópico | $E > 0$ constante; bloqueia MDF, aglomerado, madeira, ortotrópicos/viscoelásticos |
| `EB-H4` | Seção prismática uniforme | $L > 0, I > 0$ constantes em $[0, L]$ |
| `EB-H5` | Carga transversal estática uniformemente distribuída | $q$ finito e constante |
| `EB-H6` | Apoios ideais (pino em $0$, rolete em $L$) | $w(0)=w(L)=w''(0)=w''(L)=0$ |

Casos fora das hipóteses físicas são explicitamente classificados como `BLOCKED` via `validate_beam_spec()` e rejeitados por padrão em `EulerBernoulliOracle(spec)`.

## Separação entre Collocation e Avaliação (`grids.py`)

- **Pontos de colocação (`collocation_xi`)**: estritamente no interior $(0, 1)$ (estratégias `uniform_interior`, `chebyshev_interior`, `stratified_seeded`).
- **Pontos de contorno (`boundary_xi`)**: `(0.0, 1.0)`, separados dos pontos interiores.
- **Malha de avaliação (`evaluation_xi`)**: estritamente disjunta dos pontos de colocação (`assert_disjoint_grids`), verificada por distância mínima `min_separation_xi` e fingerprint SHA-256 determinístico.
  - Por padrão, `uniform_interior(64)` ($k/65$) e `midpoint_interior(100)` ($(2j+1)/200$) são matematicamente disjuntos (denominador ímpar vs. par com numerador ímpar).

## Estrutura dos Arquivos

- `hypotheses.py` — hipóteses físicas declaradas, política de bloqueio de MDF/regimes inválidos e avisos de escopo.
- `euler_bernoulli.py` — `BeamSpec`, conversores SI, escalas adimensionais, `EulerBernoulliOracle` e curvas adimensionais canônicas.
- `independent_solvers.py` — referências independentes (série de Fourier de Navier, solver BVP acoplado por diferenças finitas com algoritmo de Thomas, estênceis de alta ordem e quadratura de Simpson).
- `grids.py` — geração e validação determinística de malhas estritamente disjuntas (collocation, contorno e avaliação).
- `metrics.py` — métricas de referência em stdlib (`relative_l2_error`, erro máximo absoluto/relativo, resíduos normalizados e violações de contorno).
- `fixtures.py` e `data/provisional_beam_cases.json` — fixtures locais provisórias (`in_domain`, `ood_parametric`, `edge_case` e `blocked_cases`).
- `tests/` — suíte `unittest` independente (também executável via `pytest`).

## Comandos Reproduzíveis de Teste (CPU-only)

A partir da raiz do worktree:

```powershell
python -m unittest discover -s experiments/03-pinn/reference/tests -t experiments/03-pinn -v
```

Alternativas equivalentes:

```powershell
python -m unittest discover -s experiments/03-pinn/reference/tests -v
python -m pytest experiments/03-pinn/reference/tests -v
```

Verificação do hash SHA-256 da fixture provisória:

```powershell
python -c "import sys; sys.path.insert(0, 'experiments/03-pinn'); from reference.fixtures import compute_file_sha256; print(compute_file_sha256())"
```
