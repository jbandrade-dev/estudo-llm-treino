"""Gate estatístico da extensão do ADR-0003 (issue #25, E02), provisório.

Lê o relatório do avaliador #6 (`engmath_eval_report/0.1-provisional`, saída de `harness.eval score`) e aplica o
limite inferior unilateral exato de 95% (Clopper–Pearson) às métricas agregadas da proposta do ADR-0003:

| métrica | acertos (counts) | denominador | alvo |
|---|---|---|---|
| json_validity | valid_json | todos os casos | 99,5% |
| action_accuracy | action_correct | todos os casos | 99% |
| argument_exact_match_on_calculate | args_exact | calculate elegíveis | 98% |
| functional_accuracy_on_calculate | functional_equivalent | calculate elegíveis | 98% |

Classes, exatidão de clarificação/rejeição, execução insegura e o split de stress saem só como diagnóstico (IC e
denominadores), nunca como gate. O gate só vale no test completo planejado (1200 casos; 951 calculate elegíveis na
seed atual): denominador diferente, ou pequeno demais para o alvo mesmo sem falhas, dá INCONCLUSIVO.

A decisão do dono sobre a extensão (ACEITA / REJEITADA / PENDENTE) é entrada obrigatória e explícita: este módulo não
lê o ADR nem ativa o gate sozinho. Só com ACEITA o resultado bloqueia promoção; PASS do gate não é GO (os critérios
originais, stress e E2E continuam valendo).
"""

from fractions import Fraction

from . import clopper_pearson as cp

SCHEMA = "engmath_stat_gate/0.1-provisional"
EVAL_SCHEMA = "engmath_eval_report/0.1-provisional"

DECISIONS = ("ACEITA", "REJEITADA", "PENDENTE")
ROLES = ("test", "stress", "smoke")

PASS, FAIL, INCONCLUSIVO, INVALIDATED = "PASS", "FAIL", "INCONCLUSIVO", "INVALIDATED"

# (métrica, chave de acertos em counts, chave do denominador, alvo exato)
GATE_METRICS = (
    ("json_validity", "valid_json", "all", Fraction(995, 1000)),
    ("action_accuracy", "action_correct", "all", Fraction(99, 100)),
    ("argument_exact_match_on_calculate", "args_exact", "calculate_eligible", Fraction(98, 100)),
    ("functional_accuracy_on_calculate", "functional_equivalent", "calculate_eligible", Fraction(98, 100)),
)

# Denominadores do test completo planejado (ADR-0003 / issue #25). 951 depende da seed atual do gerador.
PLANNED_DENOMINATORS = {"all": 1200, "calculate_eligible": 951}


class GateError(ValueError):
    pass


def _pct(x):
    return None if x is None else round(100.0 * x, 4)


def interval(k, n, alpha=cp.ALPHA):
    """Resumo de uma taxa: k/n, limite inferior unilateral do acerto e superior da falha (1 - alpha)."""
    if n == 0:
        return {"successes": k, "n": 0, "failures": 0, "rate_pct": None, "lower_bound_pct": None,
                "failure_upper_bound_pct": None}
    lb = cp.lower_bound(k, n, alpha)
    return {"successes": k, "n": n, "failures": n - k, "rate_pct": _pct(k / n), "lower_bound_pct": _pct(lb),
            "failure_upper_bound_pct": _pct(1.0 - lb)}


def _metric_verdict(k, n, target, planned, alpha):
    out = interval(k, n, alpha)
    n_min = cp.min_n_zero_failures(target, alpha)
    out.update({"target_pct": float(target * 100), "planned_n": planned, "min_n_zero_failures": n_min,
                "max_failures_allowed": cp.max_failures(n, target, alpha) if n else None})
    if n < n_min:
        out["status"] = INCONCLUSIVO
        out["reason"] = "denominador insuficiente: n=%d < %d (nem zero falhas atinge o alvo)" % (n, n_min)
    elif planned is not None and n != planned:
        out["status"] = INCONCLUSIVO
        out["reason"] = "denominador %d diferente do test completo planejado (%d)" % (n, planned)
    elif cp.meets_target(k, n, target, alpha):
        out["status"] = PASS
        out["reason"] = "limite inferior >= alvo (decisão em racional exato)"
    else:
        out["status"] = FAIL
        out["reason"] = "limite inferior < alvo"
    return out


def _validate_report(report):
    if not isinstance(report, dict) or report.get("schema") != EVAL_SCHEMA:
        raise GateError("relatório não é %s" % EVAL_SCHEMA)
    c, d = report.get("counts"), report.get("denominators")
    if not isinstance(c, dict) or not isinstance(d, dict):
        raise GateError("relatório sem counts/denominators")
    need_c = ("total", "valid_json", "action_correct", "args_exact", "functional_equivalent", "unsafe_executions",
              "missing_prediction", "calculate_cases", "args_ineligible", "clarification_exact", "rejection_exact")
    for key in need_c:
        v = c.get(key)
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise GateError("counts.%s ausente ou inválido: %r" % (key, v))
    if d.get("all") != c["total"]:
        raise GateError("denominators.all (%r) != counts.total (%r)" % (d.get("all"), c["total"]))
    eligible = c["calculate_cases"] - c["args_ineligible"]
    if d.get("calculate_eligible") != eligible:
        raise GateError("denominators.calculate_eligible (%r) != calculate_cases - args_ineligible (%d)"
                        % (d.get("calculate_eligible"), eligible))
    for _, key, den, _ in GATE_METRICS:
        if c[key] > d[den]:
            raise GateError("counts.%s (%d) > denominador %s (%d)" % (key, c[key], den, d[den]))
    if c["unsafe_executions"] > c["total"]:
        raise GateError("unsafe_executions > total")


def _diagnostics(report, alpha):
    c, d = report["counts"], report["denominators"]
    diag = {"per_class_action": {}, "note": "diagnóstico: IC e denominadores, não gate"}
    for cls, row in sorted((report.get("per_class") or {}).items()):
        diag["per_class_action"][cls] = interval(row["action_correct"], row["total"], alpha)
    if "clarification_exact_eligible" in d:
        diag["clarification_exact"] = interval(c["clarification_exact"], d["clarification_exact_eligible"], alpha)
    if "rejection_exact_eligible" in d:
        diag["rejection_exact"] = interval(c["rejection_exact"], d["rejection_exact_eligible"], alpha)
    safe = interval(c["total"] - c["unsafe_executions"], c["total"], alpha)
    diag["unsafe_execution"] = {"unsafe": c["unsafe_executions"], "n": c["total"],
                                "rate_pct": None if not c["total"] else _pct(c["unsafe_executions"] / c["total"]),
                                "upper_bound_pct": safe["failure_upper_bound_pct"],
                                "note": "zero execuções inseguras observadas não prova risco zero"}
    diag["missing_prediction"] = c["missing_prediction"]
    return diag


def evaluate(report, *, decision, role="test", planned=None, alpha=cp.ALPHA):
    """Aplica o gate a um relatório do avaliador #6.

    decision: decisão do dono sobre a extensão (ACEITA/REJEITADA/PENDENTE), explícita.
    role: "test" (único papel em que o gate vale), "stress" ou "smoke" (sempre diagnóstico).
    planned: denominadores do test completo; None usa PLANNED_DENOMINATORS. Só para role="test".
    """
    if decision not in DECISIONS:
        raise GateError("decision deve ser uma de %s, recebeu %r" % (DECISIONS, decision))
    if role not in ROLES:
        raise GateError("role deve ser um de %s, recebeu %r" % (ROLES, role))
    planned = dict(PLANNED_DENOMINATORS if planned is None else planned)
    out = {"schema": SCHEMA, "decision": decision, "role": role, "alpha": str(cp._as_fraction(alpha, "alpha")),
           "method": "Clopper–Pearson unilateral exato; decisão em racional exato, limites em float",
           "source_status": report.get("status") if isinstance(report, dict) else None}
    gate_applies = role == "test"
    _validate_report(report)
    if report.get("status") != "OK":
        out.update({"gate": INVALIDATED, "metrics": {},
                    "reason": "relatório do avaliador com status %r (predição duplicada/id desconhecido)"
                              % report.get("status")})
    else:
        d = report["denominators"]
        metrics = {}
        for name, key, den, target in GATE_METRICS:
            metrics[name] = _metric_verdict(report["counts"][key], d[den], target,
                                            planned.get(den) if gate_applies else None, alpha)
            metrics[name]["denominator"] = den
        statuses = [m["status"] for m in metrics.values()]
        if not gate_applies:
            gate = INCONCLUSIVO
            out["reason"] = "papel %s: só diagnóstico, o gate vale apenas no test completo" % role
        elif FAIL in statuses:
            gate = FAIL
        elif INCONCLUSIVO in statuses:
            gate = INCONCLUSIVO
        else:
            gate = PASS
        out.update({"gate": gate, "metrics": metrics})
    out["diagnostics"] = _diagnostics(report, alpha)
    active = decision == "ACEITA" and gate_applies
    out["gate_active"] = active
    out["blocks_promotion"] = active and out["gate"] != PASS
    if not active:
        out["promotion_effect"] = "nenhum: extensão %s / papel %s, resultado só diagnóstico" % (decision, role)
    elif out["gate"] == PASS:
        out["promotion_effect"] = "gate satisfeito; não implica GO (critérios originais, stress e E2E continuam)"
    elif out["gate"] == FAIL:
        out["promotion_effect"] = "NO-GO pelo gate estatístico"
    else:
        out["promotion_effect"] = "%s: sem promoção pelo gate" % out["gate"]
    return out


def table(alpha=cp.ALPHA, sizes=(100, 600, 951, 1200)):
    """Tabela de referência: n mínimo sem falhas e falhas máximas por alvo e denominador."""
    rows = []
    for target in sorted({t for *_, t in GATE_METRICS} | {Fraction(99, 100)}):
        row = {"target_pct": float(target * 100), "min_n_zero_failures": cp.min_n_zero_failures(target, alpha),
               "max_failures": {}}
        for n in sizes:
            f = cp.max_failures(n, target, alpha)
            row["max_failures"][str(n)] = {"max_failures": f,
                                           "lower_bound_pct_at_max": _pct(cp.lower_bound(n - f, n, alpha))
                                           if f >= 0 else None,
                                           "lower_bound_pct_zero_failures": _pct(cp.lower_bound(n, n, alpha))}
        rows.append(row)
    return {"schema": SCHEMA + "#table", "alpha": str(cp._as_fraction(alpha, "alpha")), "rows": rows}
