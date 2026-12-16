"""Implementação de referência independente do Clopper–Pearson unilateral, só para testes.

Rota diferente da produção: soma a cauda pelo lado dos acertos (j = k..n) com math.comb e Fraction, sem log, sem
lgamma, sem a soma de falhas da produção, e acha o limite por bisseção diádica exata. Lenta, usar com n pequeno ou k
perto de n.
"""

import math
from fractions import Fraction


def tail_successes(k, n, p):
    p = Fraction(p)
    q = 1 - p
    return sum(math.comb(n, j) * p ** j * q ** (n - j) for j in range(k, n + 1))


def ref_lower_bound(k, n, alpha=Fraction(1, 20), bits=44):
    if k == 0:
        return Fraction(0)
    lo, hi = Fraction(0), Fraction(1)
    for _ in range(bits):
        mid = (lo + hi) / 2
        if tail_successes(k, n, mid) > alpha:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def ref_meets(k, n, target, alpha=Fraction(1, 20)):
    return n > 0 and tail_successes(k, n, Fraction(target)) <= alpha


def ref_max_failures(n, target, alpha=Fraction(1, 20)):
    best = -1
    for f in range(0, n + 1):
        if ref_meets(n - f, n, target, alpha):
            best = f
        else:
            break
    return best
