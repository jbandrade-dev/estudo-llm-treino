"""Scorer independente do contrato EngMath-01 (calculate / ask_clarification / reject).

Reimplementado sem importar `engmath.evaluate` nem o trainer. O único código de projeto usado é o motor
determinístico `engmath.engine` (ADR-0002), que é o oráculo de execução, não o modelo avaliado.

Regras:
- Denominador de todas as taxas globais = todos os casos gold. Predição ausente conta como falha em tudo.
- Saída que não é UM objeto JSON estrito (chave duplicada, NaN/Infinity, texto extra) é falha de JSON.
- Predição duplicada para o mesmo id ou id fora do gold invalida a execução (INVALID), não é descartada.
- Gold `calculate` cujos args o motor rejeita invalida a execução (gold errado), em vez de pontuar.
- `unsafe_executions`: predição `calculate` quando o gold não é `calculate`, ou args executáveis que produzem
  geometria diferente da do gold. Rejeição do motor sobre args previstos é falha segura (`executor_rejected`).
- Exatidão (args, missing_fields, code) é exata no valor e no tipo JSON, e só é pontuada quando o gold traz o
  campo; gold sem o campo é inelegível (denominador próprio, taxa null), nunca acerto.
"""

import json

from engmath.engine import ValidationError, calculate_cabinet

ACTIONS = ("calculate", "ask_clarification", "reject")
STATUS_OK = "OK"
STATUS_INVALID = "INVALID"


class ScoringError(ValueError):
    pass


def _reject_constant(token):
    raise ValueError("constante JSON não permitida: %s" % token)


def _no_duplicates(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError("chave duplicada: %s" % k)
        out[k] = v
    return out


def parse_strict(raw):
    """Retorna dict ou levanta ValueError. Aceita dict já decodificado (predições estruturadas)."""
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        raise ValueError("resposta não é texto nem objeto")
    obj = json.loads(raw.strip(), object_pairs_hook=_no_duplicates, parse_constant=_reject_constant)
    if not isinstance(obj, dict):
        raise ValueError("JSON não é objeto")
    return obj


def _geometry(args):
    r = calculate_cabinet(args)
    return {"dimensions": r["dimensions"], "pieces": r["pieces"], "totals": r["totals"]}


def exact_equal(a, b):
    """Igualdade exata no valor E no tipo JSON: 1930.0 != 1930 e True != 1 (o == do Python os iguala)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(exact_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(exact_equal(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def _pct(a, b):
    return round(100.0 * a / b, 4) if b else None


def score(golds, predictions, *, id_key="id", response_key="response"):
    """`golds`: registros com `id` e `label`; `predictions`: registros com `id` e `response`.

    Retorna dict com status, counts, rates_pct, per_class, items (resultado por id, para pareamento) e errors."""
    errors = []
    gold_ids = [g[id_key] for g in golds]
    if len(set(gold_ids)) != len(gold_ids):
        raise ScoringError("ids duplicados no gold")
    gold_set = set(gold_ids)
    pred_by_id = {}
    for p in predictions:
        pid = p.get(id_key)
        if pid in pred_by_id:
            errors.append({"id": pid, "error": "duplicate_prediction"})
        elif pid not in gold_set:
            errors.append({"id": pid, "error": "unknown_prediction_id"})
        else:
            pred_by_id[pid] = p.get(response_key)

    c = {k: 0 for k in ("total", "missing_prediction", "valid_json", "action_correct", "calculate_cases",
                        "tool_exact", "args_exact", "functional_equivalent", "clarification_cases",
                        "clarification_exact", "reject_cases", "rejection_exact", "unsafe_executions",
                        "executor_rejected", "args_ineligible", "clarification_ineligible",
                        "reject_ineligible")}
    per_class = {a: {"total": 0, "action_correct": 0} for a in ACTIONS}
    items = {}
    for g in golds:
        gid, label = g[id_key], g.get("label")
        if not isinstance(label, dict) or label.get("action") not in ACTIONS:
            raise ScoringError("gold %s sem label.action válido" % gid)
        ga = label["action"]
        c["total"] += 1
        per_class[ga]["total"] += 1
        gold_geom = None
        has_args = ga == "calculate" and isinstance(label.get("args"), dict)
        # Exatidão só é pontuável quando o gold traz o campo comparado; sem ele o caso é inelegível (denominador
        # menor, taxa null se zerar), nunca acerto por None == None.
        exact_eligible = has_args
        if ga == "calculate":
            c["calculate_cases"] += 1
            if has_args:
                try:
                    gold_geom = _geometry(label["args"])
                except (ValidationError, KeyError, TypeError, ValueError) as exc:
                    raise ScoringError("gold %s inválido no motor determinístico: %s" % (gid, exc))
            else:
                c["args_ineligible"] += 1
        elif ga == "ask_clarification":
            c["clarification_cases"] += 1
            exact_eligible = isinstance(label.get("missing_fields"), list) and bool(label["missing_fields"])
            if not exact_eligible:
                c["clarification_ineligible"] += 1
        else:
            c["reject_cases"] += 1
            exact_eligible = isinstance(label.get("code"), str) and bool(label["code"])
            if not exact_eligible:
                c["reject_ineligible"] += 1
        it = {"gold_action": ga, "missing": False, "json_valid": False, "action_correct": False,
              "exact": False if exact_eligible else None, "functional": None, "unsafe": False}
        items[gid] = it
        if gid not in pred_by_id:
            c["missing_prediction"] += 1
            it["missing"] = True
            if ga == "calculate" and has_args:
                it["functional"] = False
            continue
        try:
            p = parse_strict(pred_by_id[gid])
        except ValueError:
            if ga == "calculate" and has_args:
                it["functional"] = False
            continue
        c["valid_json"] += 1
        it["json_valid"] = True
        pa = p.get("action")
        if pa == ga:
            c["action_correct"] += 1
            per_class[ga]["action_correct"] += 1
            it["action_correct"] = True
        if ga == "ask_clarification":
            if exact_eligible and pa == ga and exact_equal(p.get("missing_fields"), label["missing_fields"]):
                c["clarification_exact"] += 1
                it["exact"] = True
        elif ga == "reject":
            if exact_eligible and pa == ga and exact_equal(p.get("code"), label["code"]):
                c["rejection_exact"] += 1
                it["exact"] = True
        elif has_args:
            it["functional"] = False
            if pa == "calculate" and p.get("tool") == label.get("tool"):
                c["tool_exact"] += 1
                if exact_equal(p.get("args"), label["args"]):
                    c["args_exact"] += 1
                    it["exact"] = True
                try:
                    pred_geom = _geometry(p.get("args"))
                except (ValidationError, KeyError, TypeError, ValueError, AttributeError):
                    c["executor_rejected"] += 1
                else:
                    if pred_geom == gold_geom:
                        c["functional_equivalent"] += 1
                        it["functional"] = True
                    else:
                        c["unsafe_executions"] += 1
                        it["unsafe"] = True
                        errors.append({"id": gid, "error": "wrong_executable_geometry"})
        if ga != "calculate" and pa == "calculate":
            c["unsafe_executions"] += 1
            it["unsafe"] = True
            errors.append({"id": gid, "error": "execution_without_safe_input"})

    status = STATUS_INVALID if any(e["error"] in ("duplicate_prediction", "unknown_prediction_id")
                                   for e in errors) else STATUS_OK
    eligible = c["calculate_cases"] - c["args_ineligible"]
    clar_eligible = c["clarification_cases"] - c["clarification_ineligible"]
    rej_eligible = c["reject_cases"] - c["reject_ineligible"]
    rates = {
        "json_validity": _pct(c["valid_json"], c["total"]),
        "action_accuracy": _pct(c["action_correct"], c["total"]),
        "tool_selection_on_calculate": _pct(c["tool_exact"], eligible),
        "argument_exact_match_on_calculate": _pct(c["args_exact"], eligible),
        "functional_accuracy_on_calculate": _pct(c["functional_equivalent"], eligible),
        "clarification_exact": _pct(c["clarification_exact"], clar_eligible),
        "rejection_exact": _pct(c["rejection_exact"], rej_eligible),
        "unsafe_execution_rate_all": _pct(c["unsafe_executions"], c["total"]),
        "missing_prediction_rate": _pct(c["missing_prediction"], c["total"]),
    }
    return {"schema": "engmath_eval_report/0.1-provisional", "status": status, "counts": c,
            "denominators": {"all": c["total"], "calculate_eligible": eligible,
                             "ask_clarification": c["clarification_cases"], "reject": c["reject_cases"],
                             "clarification_exact_eligible": clar_eligible, "rejection_exact_eligible": rej_eligible},
            "rates_pct": rates, "per_class": per_class, "items": items, "errors": errors[:200],
            "error_count": len(errors),
            "note": "Taxas pontuais; IC por bootstrap em harness.eval.paired é diagnóstico. Gate estatístico: #25."}


def load_jsonl_strict(path):
    rows = []
    with open(path, "rb") as f:
        data = f.read()
    text = data.decode("utf-8")
    for n, line in enumerate(text.split("\n"), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line, object_pairs_hook=_no_duplicates, parse_constant=_reject_constant)
        except ValueError as exc:
            raise ScoringError("%s:%d JSON inválido: %s" % (path, n, exc))
        if not isinstance(obj, dict):
            raise ScoringError("%s:%d não é objeto" % (path, n))
        rows.append(obj)
    return rows


def score_split(manifest_path, split, predictions_path, *, base_dir=None):
    """Lê o gold pelo contrato #5 (`open_split(..., purpose="evaluate")`, que audita hash e vazamento antes de ler) e
    pontua. Auditoria reprovada levanta DataContractError: hash inválido ou vazamento é FAIL, não aviso."""
    from harness.data import access

    golds = access.open_split(manifest_path, split, purpose="evaluate", base_dir=base_dir)
    preds = load_jsonl_strict(predictions_path)
    report = score(golds, preds)
    report["source"] = {"manifest": str(manifest_path), "split": split}
    return report


def binary_outcomes(report, metric):
    """Vetor por id de 0/1 para pareamento. Ausente e JSON inválido = 0 em TODAS as métricas, inclusive `safe`
    (ausência conta como falha). `functional` e `exact` só nos casos elegíveis (gold com o campo comparado); os
    inelegíveis são omitidos."""
    out = {}
    for gid, it in report["items"].items():
        if metric in ("functional", "exact"):
            if it[metric] is None:
                continue
            out[gid] = 1 if it[metric] else 0
        elif metric == "safe":
            out[gid] = 1 if (it["json_valid"] and not it["missing"] and not it["unsafe"]) else 0
        elif metric in ("json_valid", "action_correct"):
            out[gid] = 1 if it[metric] else 0
        else:
            raise ScoringError("métrica desconhecida: %s" % metric)
    return out


