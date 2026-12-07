"""Clopper–Pearson unilateral exato (issue #25, E02), provisório. Somente stdlib, CPU, sem rede.

Convenção: `k` acertos em `n` casos, confiança 1 - alpha (alpha = 1/20, unilateral, 95%).

- Limite inferior da taxa de acerto: o `L` tal que P(X >= k | p = L) = alpha, X ~ Binomial(n, p); L = 0 se k = 0.
- Limite superior da taxa de falha: 1 - L. Com zero falhas vale 1 - alpha ** (1 / n): zero falhas observadas não
  prova risco zero.

Duas rotas de cálculo, de propósito diferentes:

- `lower_bound` devolve o valor em float (bisseção sobre a cauda binomial em espaço log), para relatório.
- `meets_target` decide o gate em aritmética racional exata: L >= alvo  <=>  P(X >= k | p = alvo) <= alpha, porque a
  cauda superior cresce com p. Na igualdade o limite é exatamente o alvo e o gate passa. Nada de tolerância em float
  numa fronteira de gate.
"""

import math
from fractions import Fraction

ALPHA = Fraction(1, 20)


class StatError(ValueError):
    pass


def _check_counts(k, n):
    for name, v in (("k", k), ("n", n)):
        if isinstance(v, bool) or not isinstance(v, int):
            raise StatError("%s deve ser inteiro, recebeu %r" % (name, v))
    if n < 0 or k < 0 or k > n:
        raise StatError("contagens inválidas: k=%d, n=%d" % (k, n))


def _as_fraction(x, name):
    """Alvo/alfa como fração exata. float é recusado: 0.995 em float não é 995/1000."""
    if isinstance(x, bool) or isinstance(x, float):
        raise StatError("%s deve ser str, int ou Fraction (float perde exatidão): %r" % (name, x))
    try:
        f = Fraction(x)
    except (TypeError, ValueError) as exc:
        raise StatError("%s inválido: %r (%s)" % (name, x, exc))
    if not (0 < f < 1):
        raise StatError("%s deve estar em (0, 1): %s" % (name, x))
    return f


def upper_tail_exact(k, n, p):
    """P(X >= k | n, p) exato (Fraction). Soma pelo lado das falhas: P(F <= n - k), F ~ Binomial(n, 1 - p)."""
    _check_counts(k, n)
    p = Fraction(p)
    if not (0 <= p <= 1):
        raise StatError("p fora de [0, 1]: %s" % p)
    if k == 0:
        return Fraction(1)
    a, d = p.numerator, p.denominator
    b = d - a
    num = 0
    comb = 1
    for i in range(0, n - k + 1):  # i = falhas
        if i:
            comb = comb * (n - i + 1) // i
        num += comb * b ** i * a ** (n - i)
    return Fraction(num, d ** n)


def meets_target(k, n, target, alpha=ALPHA):
    """True sse o limite inferior unilateral exato (1 - alpha) de k/n é >= target. Decisão em racional exato."""
    _check_counts(k, n)
    t = _as_fraction(target, "target")
    a = _as_fraction(alpha, "alpha")
    if n == 0:
        return False
    return upper_tail_exact(k, n, t) <= a


def _log_upper_tail(k, n, p):
    """log P(X >= k | n, p) em float, soma log-sum-exp pelo lado das falhas."""
    if k == 0:
        return 0.0
    if p <= 0.0:
        return -math.inf
    if p >= 1.0:
        return 0.0
    lp, lq = math.log(p), math.log1p(-p)
    lg_n = math.lgamma(n + 1)
    terms = [lg_n - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lq + (n - i) * lp for i in range(n - k + 1)]
    m = max(terms)
    return m + math.log(math.fsum(math.exp(t - m) for t in terms))


def lower_bound(k, n, alpha=ALPHA):
    """Limite inferior unilateral exato de Clopper–Pearson (float). k = n tem forma fechada alpha ** (1/n)."""
    _check_counts(k, n)
    a = float(_as_fraction(alpha, "alpha"))
    if n == 0:
        raise StatError("n = 0: sem denominador não há limite")
    if k == 0:
        return 0.0
    if k == n:
        return a ** (1.0 / n)
    la = math.log(a)
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if mid in (lo, hi):
            break
        if _log_upper_tail(k, n, mid) > la:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def failure_upper_bound(k, n, alpha=ALPHA):
    """Limite superior unilateral (1 - alpha) da taxa de falha = 1 - limite inferior da taxa de acerto."""
    return 1.0 - lower_bound(k, n, alpha)


def max_failures(n, target, alpha=ALPHA):
    """Maior número de falhas f com que n - f acertos ainda atingem o alvo; -1 se nem zero falhas basta."""
    _check_counts(0, n)
    f = -1
    while f + 1 <= n and meets_target(n - (f + 1), n, target, alpha):
        f += 1
    return f


def min_n_zero_failures(target, alpha=ALPHA):
    """Menor n em que n/n atinge o alvo (target ** n <= alpha), exato."""
    t = _as_fraction(target, "target")
    a = _as_fraction(alpha, "alpha")
    n = max(1, int(math.log(a) / math.log(t)) - 2)  # abaixo do valor exato; sobe com a comparação racional
    while t ** n > a:
        n += 1
    return n
