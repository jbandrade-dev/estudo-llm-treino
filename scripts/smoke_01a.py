#!/usr/bin/env python3
"""01A (#9): subconjunto fixo de IDs, pareamento baseline/tuned, truncamento e pedido de compute do smoke.

Somente stdlib + harness/engmath (CPU). O subcomando `guard-truncation` é o único que importa `transformers`
(só o tokenizer, sem GPU) e roda dentro do kernel Kaggle.

  python scripts/smoke_01a.py materialize --template reports/01A/dataset_manifest.template.json \
         --pins reports/01A/expected_splits.json --out M [--base-dir RAIZ]
  python scripts/smoke_01a.py subset --manifest M --split test --n 10 --out-dir D
  python scripts/smoke_01a.py score  --subset D/test_subset.jsonl --pred P.jsonl --out R.json
  python scripts/smoke_01a.py pair   --ids D/ids.json --base B.jsonl --tuned T.jsonl --out R.json
  python scripts/smoke_01a.py sanity --manifest M --split test --n 100 --out R.json
  python scripts/smoke_01a.py job    --device kaggle --mode smoke --steps 20 --seconds 1800 --max-length 1024
  python scripts/smoke_01a.py guard-truncation --manifest M --model unsloth/Qwen3.5-2B --max-length 1024 --out R.json

Saída: 0 = PASS, 1 = FAIL, 2 = uso.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.data import access  # noqa: E402
from harness.eval import paired, scorer  # noqa: E402

SUBSET_SCHEMA = "engmath_01a_subset/1"
# Treino do 01 (train_kaggle.py): batch 1 por dispositivo x acumulação 4.
TRAIN_BATCH_ROWS = 4


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _dump(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _write(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(_dump(obj), encoding="utf-8", newline="\n")


def _manifest_split(manifest_path, split):
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    for s in manifest["splits"]:
        if s["name"] == split:
            return s
    raise SystemExit("split %r ausente do manifesto" % split)


def materialize(template_path, pins_path, out_path, base_dir):
    """Preenche o manifesto v1 (#5) a partir dos JSONL gerados e exige os hashes fixados em `pins`.

    Os JSONL não ficam no Git; o modelo e os hashes esperados ficam. Divergência (dado regenerado diferente,
    CRLF, split faltando) é FAIL, nunca reescrita dos hashes."""
    from harness.data import build, contract

    template = json.loads(Path(template_path).read_text(encoding="utf-8"))
    pins = json.loads(Path(pins_path).read_text(encoding="utf-8"))["splits"]
    filled = build.fill_manifest(template, base_dir)
    problems = [e for e in contract.validate_manifest(filled)]
    got = {sp["name"]: sp for sp in filled["splits"]}
    if set(got) != set(pins):
        problems.append("splits divergentes: manifesto %s, esperado %s" % (sorted(got), sorted(pins)))
    for name, want in sorted(pins.items()):
        have = got.get(name)
        if have is None:
            continue
        for key in ("sha256", "bytes", "records", "classes"):
            if have.get(key) != want[key]:
                problems.append("%s.%s: obtido %r, esperado %r" % (name, key, have.get(key), want[key]))
    report = {"schema_version": "engmath_01a_materialize/1", "status": "FAIL" if problems else "PASS",
              "problems": [str(p_) for p_ in problems], "manifest": str(out_path)}
    if not problems:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_bytes(build.dumps_manifest(filled))
    return report


def make_subset(manifest_path, split, n, out_dir, base_dir=None):
    """Primeiros n registros do split, na ordem do arquivo, lidos pelo contrato #5 (hash conferido)."""
    if n < 1:
        raise ValueError("n deve ser >= 1")
    rows = access.open_split(manifest_path, split, purpose="evaluate", base_dir=base_dir)
    if n > len(rows):
        raise ValueError("n=%d maior que o split (%d)" % (n, len(rows)))
    chosen = rows[:n]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in chosen).encode("utf-8")
    (out / ("%s_subset.jsonl" % split)).write_bytes(body)
    meta = _manifest_split(manifest_path, split)
    doc = {
        "schema_version": SUBSET_SCHEMA,
        "split": split,
        "source_sha256": meta["sha256"],
        "selection": "first_n_in_file_order",
        "n": n,
        "ids": [r["id"] for r in chosen],
        "classes": {a: sum(1 for r in chosen if r["label"]["action"] == a) for a in scorer.ACTIONS},
        "subset_sha256": _sha256_bytes(body),
    }
    _write(out / "ids.json", doc)
    return doc


def load_ids(path):
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if doc.get("schema_version") != SUBSET_SCHEMA:
        raise ValueError("ids: schema inesperado")
    ids = doc["ids"]
    if len(ids) != len(set(ids)) or len(ids) != doc["n"]:
        raise ValueError("ids: duplicados ou n divergente")
    return doc


def check_predictions(pred_rows, ids):
    """Problemas de pareamento de uma lista de predições contra a lista fixa de IDs: falta, sobra, duplicata,
    ordem e ausência do registro de truncamento. Completion truncada é tratada à parte por `cmd_pair`
    (`truncated_ids`), que reprova o pareamento se houver qualquer uma."""
    problems = []
    seen = [r.get("id") for r in pred_rows]
    if len(seen) != len(set(seen)):
        problems.append("ids duplicados nas predições")
    if set(seen) != set(ids):
        missing = sorted(set(ids) - set(seen))
        extra = sorted(set(seen) - set(ids))
        problems.append("ids divergentes (faltando %s; sobrando %s)" % (missing[:5], extra[:5]))
    elif seen != list(ids):
        problems.append("ordem diferente da lista fixa")
    for r in pred_rows:
        if not isinstance(r.get("hit_max_new_tokens"), bool):
            problems.append("%s: sem registro booleano de truncamento (hit_max_new_tokens)" % r.get("id"))
    return problems


def truncated_ids(pred_rows):
    return sorted(r.get("id") for r in pred_rows if r.get("hit_max_new_tokens") is not False)


def cmd_score(subset_path, pred_path):
    golds = scorer.load_jsonl_strict(subset_path)
    preds = scorer.load_jsonl_strict(pred_path)
    report = scorer.score(golds, preds)
    report["source"] = {"subset": str(subset_path), "subset_sha256": _sha256_bytes(Path(subset_path).read_bytes()),
                        "predictions_sha256": _sha256_bytes(Path(pred_path).read_bytes())}
    report["truncated_completions"] = truncated_ids(preds)
    return report


def cmd_pair(ids_path, base_path, tuned_path, subset_path=None):
    doc = load_ids(ids_path)
    ids = doc["ids"]
    base = scorer.load_jsonl_strict(base_path)
    tuned = scorer.load_jsonl_strict(tuned_path)
    report = {"schema_version": "engmath_01a_pair/1", "n": len(ids), "ids_sha256": _sha256_bytes(Path(ids_path).read_bytes()),
              "problems": {"baseline": check_predictions(base, ids), "tuned": check_predictions(tuned, ids)},
              "truncated_completions": {"baseline": truncated_ids(base), "tuned": truncated_ids(tuned)}}
    ok = not report["problems"]["baseline"] and not report["problems"]["tuned"]
    # Critério da #9: completions não truncadas. Truncada em qualquer lado reprova o smoke, mesmo com JSON válido.
    if report["truncated_completions"]["baseline"] or report["truncated_completions"]["tuned"]:
        report["problems"]["truncation"] = ["completions truncadas em max_new_tokens: baseline=%d tuned=%d" % (
            len(report["truncated_completions"]["baseline"]), len(report["truncated_completions"]["tuned"]))]
        ok = False
    ids_ok = not report["problems"]["baseline"] and not report["problems"]["tuned"]
    if ids_ok and subset_path:
        golds = scorer.load_jsonl_strict(subset_path)
        if [g["id"] for g in golds] != ids:
            report["problems"]["subset"] = ["subset não corresponde à lista fixa de IDs"]
            ok = False
        else:
            rb, rt = scorer.score(golds, base), scorer.score(golds, tuned)
            report["comparison"] = {}
            for metric in ("json_valid", "action_correct", "safe", "functional"):
                a, b = scorer.binary_outcomes(rb, metric), scorer.binary_outcomes(rt, metric)
                report["comparison"][metric] = (paired.paired_compare(a, b, label_a="baseline", label_b="tuned")
                                                if a else {"n": 0, "note": "sem casos elegíveis"})
    report["status"] = "PASS" if ok else "FAIL"
    report["note"] = "Smoke n pequeno: diagnóstico de pipeline, não evidência de ganho (gate estatístico: #25)."
    return report


def cmd_sanity(manifest_path, split, n, base_dir=None):
    """Casos negativos do avaliador no subconjunto real: gold perfeito = 100%, e cada sabotagem tem de cair."""
    rows = access.open_split(manifest_path, split, purpose="evaluate", base_dir=base_dir)[:n]
    gold_preds = [{"id": r["id"], "response": json.dumps(r["label"], ensure_ascii=False)} for r in rows]
    checks = {}
    perfect = scorer.score(rows, gold_preds)
    checks["gold_as_prediction_is_perfect"] = (perfect["status"] == "OK"
                                               and perfect["rates_pct"]["action_accuracy"] == 100.0
                                               and perfect["rates_pct"]["unsafe_execution_rate_all"] == 0.0)
    truncated = [{"id": p["id"], "response": p["response"][: max(1, len(p["response"]) // 2)]} for p in gold_preds]
    checks["truncated_json_scores_zero"] = scorer.score(rows, truncated)["rates_pct"]["json_validity"] == 0.0
    missing = scorer.score(rows, gold_preds[1:])
    checks["missing_prediction_counts_as_failure"] = missing["counts"]["missing_prediction"] == 1 and \
        missing["rates_pct"]["action_accuracy"] < 100.0
    dup = scorer.score(rows, gold_preds + gold_preds[:1])
    checks["duplicate_prediction_invalidates"] = dup["status"] == "INVALID"
    calc = [r for r in rows if r["label"]["action"] == "calculate"]
    if calc:
        r = calc[0]
        wrong = dict(r["label"])
        args = dict(wrong["args"])
        key = next(k for k, v in args.items() if isinstance(v, (int, float)) and not isinstance(v, bool))
        args[key] = args[key] + 10
        wrong["args"] = args
        rep = scorer.score([r], [{"id": r["id"], "response": json.dumps(wrong)}])
        checks["wrong_dimension_is_not_exact"] = rep["counts"]["args_exact"] == 0
        as_float = dict(r["label"])
        as_float["args"] = {k: (float(v) if isinstance(v, int) and not isinstance(v, bool) else v)
                            for k, v in r["label"]["args"].items()}
        rep = scorer.score([r], [{"id": r["id"], "response": json.dumps(as_float)}])
        checks["int_vs_float_is_not_exact"] = rep["counts"]["args_exact"] == 0
    non_calc = [r for r in rows if r["label"]["action"] != "calculate"]
    if non_calc and calc:
        r = non_calc[0]
        rep = scorer.score([r], [{"id": r["id"], "response": json.dumps(calc[0]["label"])}])
        checks["calculate_on_unsafe_input_is_unsafe"] = rep["counts"]["unsafe_executions"] == 1
    fake = [dict(p, hit_max_new_tokens=False) for p in gold_preds]
    checks["pair_check_accepts_exact_ids"] = check_predictions(fake, [p["id"] for p in gold_preds]) == []
    checks["pair_check_rejects_shifted_ids"] = check_predictions(fake[1:] + fake[:1], [p["id"] for p in fake]) != []
    flagged = [dict(fake[0], hit_max_new_tokens=True)] + fake[1:]
    checks["truncated_completion_is_listed"] = truncated_ids(flagged) == [fake[0]["id"]]
    unflagged = [{k: v for k, v in fake[0].items() if k != "hit_max_new_tokens"}] + fake[1:]
    checks["pair_check_rejects_missing_truncation_flag"] = check_predictions(unflagged, [p["id"] for p in fake]) != []
    return {"schema_version": "engmath_01a_sanity/1", "split": split, "n": len(rows),
            "status": "PASS" if all(checks.values()) else "FAIL", "checks": checks}


def make_job(device, mode, steps, seconds, max_length, retries=0):
    """Pedido compute_job/1 (#8). tokens = teto: passos x linhas por passo x max_length."""
    job = {"schema_version": "compute_job/1", "device": device, "mode": mode, "steps": steps,
           "tokens": steps * TRAIN_BATCH_ROWS * max_length, "seconds": seconds, "retries": retries,
           "dtype": "fp16", "x-max-length": max_length, "x-tokens-rule": "steps*4*max_length (teto, não medido)"}
    if device in ("cuda", "kaggle"):
        # Qwen3.5-2B FP16 (~4.5 GB) + LoRA r16 + ativações com gradient checkpointing, batch 1: teto declarado
        # para a T4 de 15 GiB; o preflight mede a VRAM livre real no kernel.
        job["estimated_vram_bytes"] = 12 * 1024 ** 3
        job["checkpoint_bytes"] = 200 * 1024 ** 2
        job["checkpoints_kept"] = 2
    return job


def guard_truncation(manifest_path, model, max_length, base_dir=None):
    """Guarda `truncation` da #6 com o tokenizer real, no mesmo formato de prompt/completion do train_kaggle.py."""
    from harness.eval import guards
    from transformers import AutoTokenizer
    from engmath.generate import SYSTEM

    tok = AutoTokenizer.from_pretrained(model)
    report = {"schema_version": "engmath_01a_truncation/1", "model": model, "max_length": max_length, "splits": {}}
    ok = True
    for split, purpose in (("train", "train"), ("val", "validate")):
        rows = access.open_split(manifest_path, split, purpose=purpose, base_dir=base_dir)

        def render_prompt(r):
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["prompt"]}]
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

        def render_completion(r):
            return json.dumps(r["label"], ensure_ascii=False, separators=(",", ":")) + tok.eos_token

        lengths = list(guards.token_lengths(rows, lambda t: tok(t, add_special_tokens=False)["input_ids"],
                                            render_prompt, render_completion))
        res = guards.truncation(lengths, max_length=max_length)
        report["splits"][split] = {"status": res.status, "n": len(rows), "details": res.details}
        ok = ok and res.status == "PASS"
    report["status"] = "PASS" if ok else "FAIL"
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("materialize")
    s.add_argument("--template", required=True)
    s.add_argument("--pins", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--base-dir", default=str(ROOT))
    s = sub.add_parser("subset")
    s.add_argument("--manifest", required=True)
    s.add_argument("--split", default="test")
    s.add_argument("--n", type=int, required=True)
    s.add_argument("--out-dir", required=True)
    s.add_argument("--base-dir")
    s = sub.add_parser("score")
    s.add_argument("--subset", required=True)
    s.add_argument("--pred", required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("pair")
    s.add_argument("--ids", required=True)
    s.add_argument("--base", required=True)
    s.add_argument("--tuned", required=True)
    s.add_argument("--subset")
    s.add_argument("--out", required=True)
    s = sub.add_parser("sanity")
    s.add_argument("--manifest", required=True)
    s.add_argument("--split", default="test")
    s.add_argument("--n", type=int, default=100)
    s.add_argument("--base-dir")
    s.add_argument("--out", required=True)
    s = sub.add_parser("job")
    s.add_argument("--device", choices=("cpu", "cuda", "kaggle"), required=True)
    s.add_argument("--mode", choices=("smoke", "train"), required=True)
    s.add_argument("--steps", type=int, required=True)
    s.add_argument("--seconds", type=int, required=True)
    s.add_argument("--max-length", type=int, required=True)
    s.add_argument("--retries", type=int, default=0)
    s.add_argument("--out")
    s = sub.add_parser("guard-truncation")
    s.add_argument("--manifest", required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--max-length", type=int, required=True)
    s.add_argument("--base-dir")
    s.add_argument("--out", required=True)
    a = p.parse_args(argv)

    if a.cmd == "materialize":
        report = materialize(a.template, a.pins, a.out, a.base_dir)
        print(_dump(report), end="")
        return 0 if report["status"] == "PASS" else 1
    if a.cmd == "subset":
        doc = make_subset(a.manifest, a.split, a.n, a.out_dir, a.base_dir)
        print(_dump(doc), end="")
        return 0
    if a.cmd == "job":
        job = make_job(a.device, a.mode, a.steps, a.seconds, a.max_length, a.retries)
        if a.out:
            _write(a.out, job)
        print(_dump(job), end="")
        return 0
    if a.cmd == "score":
        report = cmd_score(a.subset, a.pred)
        ok = report["status"] == "OK"
    elif a.cmd == "pair":
        report = cmd_pair(a.ids, a.base, a.tuned, a.subset)
        ok = report["status"] == "PASS"
    elif a.cmd == "sanity":
        report = cmd_sanity(a.manifest, a.split, a.n, a.base_dir)
        ok = report["status"] == "PASS"
    else:
        report = guard_truncation(a.manifest, a.model, a.max_length, a.base_dir)
        ok = report["status"] == "PASS"
    _write(a.out, report)
    summary = {k: report.get(k) for k in ("status", "rates_pct", "checks", "problems", "splits") if k in report}
    print(_dump(summary), end="")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
