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

### Política fail-closed (revisão REV13)

- **Material por allowlist exata** (`ALLOWED_MATERIAL_TAGS`): somente `isotropic_linear_elastic_reference`, `isotropic_linear_elastic_steel_reference` e `isotropic_linear_elastic_aluminum_reference`. Tags vazias, desconhecidas, com variação de caixa/espaço, compósitos ou não lineares retornam `UNSUPPORTED_MATERIAL_NOT_ALLOWLISTED`; a denylist (tokens e substrings, p.ex. `MDF18mm`, `medium density fiberboard`, `*_composite`) retorna `UNSUPPORTED_MATERIAL_NON_ISOTROPIC_CREEP`. Essas tags representam materiais idealizados, não graus de material certificados.
- **Violações não removíveis** (`HARD_VIOLATION_CODES`): parâmetro inválido, material, domínio numérico (EI ou escalas derivadas com overflow/underflow float64, inclusive subnormais com $q \ne 0$), seção inconsistente e limiares de validação não finitos/não positivos. `enforce_physical_regime=False` relaxa **apenas** as heurísticas de regime (`RELAXABLE_REGIME_VIOLATION_CODES`: $L/h$, pequenas deflexões/rotações) para estudo matemático; o relatório continua `BLOCKED`.
- O mesmo contrato (`require_admissible_spec`) vale para o oráculo e para os solvers independentes (Navier e BVP por diferenças finitas), que também rejeitam `x` não finito.
- **Seção**: `b` e `h` juntos implicam seção retangular e exigem $I = b h^3/12$ (tolerância relativa $10^{-9}$); para outra seção, declarar `section_type="generic_prismatic"`. Sem `h`, a esbeltez fica `UNVERIFIED_HEIGHT_NOT_PROVIDED` (não comprovada).
- **Escopo das heurísticas**: $L/h \ge 10$ e os limites de deflexão/rotação são heurísticas do modelo; não há verificação de tensão, escoamento, flambagem/estabilidade, resistência ou ligações. `VALID` não prova nenhuma dessas propriedades.
- Carga negativa é admitida matematicamente e exige apoios bilaterais idealizados (reação negativa); um rolete unilateral sem ancoragem não é representado.

### Envelope numérico float64 explícito (revisão REV13-R2)

- Toda magnitude não nula entre $L$, $E$, $I$, $EI$, $|q|$, $b$, $h$ deve estar em `[NUMERICAL_ENVELOPE_MIN, NUMERICAL_ENVELOPE_MAX] = [1e-30, 1e30]` (unidades SI; $q = \pm 0$ é admitido). Fora disso: `NUMERICAL_DOMAIN_VIOLATION` (não removível). Dentro do envelope, o pior produto intermediário (≈ $q^2 L^5$ contra $384\,\pi^5 EI$) fica em ≈ $10^{\pm 250}$, longe de overflow e de underflow normal; assim, nem oráculo nem Navier/BVP podem gerar `inf` ou falso zero. Exemplo bloqueado: `BeamSpec(1, 7e305, 1, 1e150)` (antes `max_deflection_m()` e Navier retornavam `0.0`). É um envelope numérico, não uma afirmação de plausibilidade física.
- O validador verifica também as mesmas expressões usadas pelo oráculo e pelos solvers (incluindo $384EI$, $24EI$, $240EI$, $\pi^5 EI$, $\pi^3 EI$), como defesa em profundidade.
- Consultas pontuais exigem $x = 0$ ou $x/L \ge$ `MIN_INTERIOR_QUERY_XI` $= 10^{-100}$. Como salvaguarda final, qualquer saída cujo valor exato é não nulo (p.ex. $w$, $w''$, $M$ em $(0, L)$ com $q \ne 0$) e que resulte abaixo do menor float64 normal levanta `DomainValidationError` em vez de retornar zero.
- `build_separated_grids` exige $L$ no envelope e reverifica as malhas **físicas** após $x = \xi L$: pontos estritamente em $(0, L)$, sem duplicatas, e separação colocação/avaliação $\ge \tfrac12 \cdot$ separação em $\xi$ $\cdot L$ (`GridBundle.min_separation_x_m`).
- O envelope protege contra overflow/underflow, **não** contra cancelamento subtrativo nem erro de fase; isso é tratado pontualmente abaixo.

### Estabilidade junto aos apoios (revisão REV13-R3)

- `deflection_expanded_form` (forma expandida do Roadmap) é avaliada em aritmética racional exata (`Fraction`) sobre os valores binários de $L, E, I, q, x$ e arredondada uma única vez. Em float64 o colchete $L^3 - 2Lx^2 + x^3$ tem número de condição $\approx 4L/(L-x)$ e gerava falsos zeros e sinais trocados junto a $x = L$ (p.ex. `BeamSpec(1.3, 1, 1, 1e-6)` em `nextafter(1.3, 0)`). Agora retorna zero exato nos apoios e o valor corretamente arredondado nos demais pontos. A forma fatorada (`deflection`) continua sendo a principal.
- Séries de Navier: modos ímpares são simétricos ($\sin n\pi(1-\xi) = \sin n\pi\xi$), então a fase usa a distância ao apoio mais próximo $d = \min(x, L-x)$, calculada antes da divisão por $L$ ($L - x$ é exato para $x \ge L/2$). Resultado: zero exato em $x = 0$ e $x = L$, simetria bit a bit $w(x) = w(L-x)$ para $x \in [L/2, L]$, e erro junto aos apoios limitado só pelo truncamento da série (cota relativa $32/(\pi^4(2N-1)^3)$ para $w$ e $8/(\pi^2(2N-1))$ para $w''$, com $N$ termos ímpares). Série finita não tem precisão de série infinita.
- `solve_bvp_finite_difference` fixa `x_m[0] = 0` e `x_m[-1] = L` exatamente ($N \cdot \mathrm{fl}(L/N)$ podia passar de $L$, p.ex. $L = 0{,}1$, $N = 11$) e verifica que os nós são estritamente crescentes. Os valores nodais do solver não mudam.
- `from_dimensionless_x` aplica o mesmo contrato de consulta do oráculo: coordenadas com $x/L <$ `MIN_INTERIOR_QUERY_XI` (p.ex. $\xi = 10^{-101}$) levantam `DomainValidationError`, então toda coordenada devolvida pode ser avaliada.

## Separação entre Collocation e Avaliação (`grids.py`)

- **Pontos de colocação (`collocation_xi`)**: estritamente no interior $(0, 1)$ (estratégias `uniform_interior`, `chebyshev_interior`, `stratified_seeded`).
- **Pontos de contorno (`boundary_xi`)**: `(0.0, 1.0)`, separados dos pontos interiores.
- **Malha de avaliação (`evaluation_xi`)**: estritamente disjunta dos pontos de colocação (`assert_disjoint_grids`), verificada por distância mínima `min_separation_xi` e fingerprint SHA-256 determinístico.
  - Por padrão, `uniform_interior(64)` ($k/65$) e `midpoint_interior(100)` ($(2j+1)/200$) são matematicamente disjuntos: $200k = 65(2j+1)$ exigiria par = ímpar; a distância mínima é $5/13000 = 1/2600$.
  - `min_separation_xi` precisa ser finito e $> 0$ (NaN/Inf/zero são rejeitados, inclusive na fixture via `validate_grid_config`).
- **Disjunção espacial não é holdout de parâmetros**: todos os casos válidos colapsam para a mesma curva $\hat{w}(\xi)$, então o split `ood_parametric` difere apenas dimensionalmente, não em física. A separação de malhas e splits é pré-condição para avaliação futura; nenhum treino ocorreu nesta issue.

## Métricas (`metrics.py`)

- `relative_l2_error` é a norma euclidiana **discreta e não ponderada** nos pontos fornecidos (não é a norma $L^2$ integral em malhas não uniformes, que exigiria pesos de quadratura). Usa `math.hypot` escalado; overflow, underflow silencioso de erro não nulo e resultados não finitos levantam `ValueError`.
- `peak_magnitude_relative_error` (alias legado `max_deflection_relative_error`) compara apenas magnitudes de pico: é insensível a sinal/posição (predição invertida dá 0 com L2 relativo 2) e não deve ser usada como gate isolado.
- Política única de razões (`_finite_ratio`) em todas as métricas, inclusive `normalized_residual_norms` (por elemento e RMS) e `boundary_violation_metrics`: operandos não finitos, escala $\le 0$, overflow e qualquer resultado não nulo abaixo do menor float64 normal (zero ou subnormal) levantam `ValueError`; numerador exatamente zero retorna 0. Escalas de `BeamScales` precisam ser 0 (normalização indefinida → `None`, caso $q = 0$) ou float normal $> 0$, e coerentes com `load_scale_n_per_m`: escalas de deflexão/curvatura nulas exatamente quando a carga é nula (escala adulterada levanta `ValueError`).
- Amostras booleanas (`True`/`False`) são rejeitadas por todas as métricas. O RMS dos resíduos é escalado por $L^\infty$ antes da norma, então um RMS representável (p.ex. `[1e308] * 4`) não é rejeitado por overflow intermediário.

## Fixtures (`fixtures.py`)

O loader é fail-closed: JSON estrito (sem `NaN`/`Infinity`, sem chaves duplicadas), conjuntos exatos de chaves, números finitos tipados, enum de split (`in_domain`, `ood_parametric`, `edge_case`), `case_id` único, identidade física única entre os casos válidos, metadados de malha validados e coerência de cada caso com o validador de domínio. O formato continua provisório e local; não antecipa schemas de outras issues.

- **Identidade física da tarefa (REV13-R2-2)**: a resposta Euler–Bernoulli depende só de $(L, EI, q)$. Dois casos válidos são duplicatas se $L$, $E \cdot I$ e $q$ coincidem com `PHYSICAL_IDENTITY_REL_TOL = 1e-12` (comparação por tolerância, sem efeito de arredondamento de dígitos; $+0{,}0 \equiv -0{,}0$), em qualquer split. Atributos não determinantes (`case_id`, split, notas, material, `width_m`, `height_m`, `section_type`) são ignorados: seção retangular implícita/explícita, `generic_prismatic`, carga $\pm 0$ e troca $E/I$ com mesmo produto não escondem duplicatas. `physical_parameter_fingerprint` é o SHA-256 de $(L, EI, q)$ canonicalizados (formato `.12e`, ou seja 13 dígitos significativos, zero sem sinal); é rótulo diagnóstico, não identidade exclusiva. A equivalência por tolerância é relação par a par e não transitiva ($A \sim B$, $B \sim C$, $A \not\sim C$ é possível); não usar como classe de equivalência nem chave única. Isso é distinto do colapso adimensional universal em $\hat w(\xi)$, que é limitação científica do desenho dos splits, não duplicata.
- **SI e sinais exatos (REV13-R2-5)**: `units` deve ser exatamente `FIXTURE_SI_UNITS` (`m`, `Pa`, `m^4`, `N/m`, `rad`, `m^-1`, `N*m`, `N`, `J`) e `sign_convention` exatamente a convenção declarada; qualquer outro rótulo é rejeitado (os campos numéricos são lidos como SI).
- **Expectativas sem ground truth circular**: cada `expected` é recalculado em aritmética racional exata (`fractions.Fraction`) por `exact_rational_expected_summaries`, implementação independente do oráculo (sem código compartilhado nem arredondamento float64): $|q|L^4/EI$, $5qL^4/(384EI)$, $w(L/4) = 57qL^4/(6144EI)$, $qL^3/(24EI)$, $qL^2/8$, $qL/2$, $-qL^2/(8EI)$, $q^2L^5/(240EI)$. Exige igualdade com tolerância relativa $10^{-12}$ (zero exato quando o valor exato é zero). O oráculo float64 continua sendo testado contra a fixture.

## Estênceis independentes

- 4ª derivada central `[1, -4, 6, -4, 1]/h^4`: erro $O(h^2)$, exata até grau 5.
- 2ª derivada unilateral `[35, -104, 114, -56, 11]/(12h^2)`: exata até grau 4, mas de **terceira ordem** ($O(h^3)$; para $x^5$ em $0$ retorna $100h^3$).
- A 4ª derivada da série de Navier não converge uniformemente nas extremidades; não usá-la como prova pontual da EDO no contorno.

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
