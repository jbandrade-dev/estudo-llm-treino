"""Smoke CPU: resume vs contínuo, com tolerância, e prova de que o teste discrimina (mutações).

1. Contínuo: N passos sem interrupção -> estado A.
2. Interrompido: sessão 1 limitada a k passos (para com checkpoint, run_state BLOCKED), sessão 2 com
   novo treinador retoma do checkpoint e completa N -> estado B. Exige A ~= B (rtol/atol).
3. Mutações: repetir 2 descartando, no resume, cada componente (optimizer, scheduler, rng, cursor, model).
   Cada mutação deve DIVERGIR; uma mutação que passa significa que o teste não enxerga aquele componente.
"""

import math
import tempfile
import time
from pathlib import Path

from . import checkpoint as ckpt_mod
from .runner import Limits, run, trainer_state
from .synthetic import COMPONENTS, SyntheticTrainer

REPORT_SCHEMA = "compute_smoke/1"


def compare_states(a, b, rtol=1e-12, atol=0.0, path=""):
    """Lista de caminhos divergentes. Números comparados com tolerância; o resto por igualdade exata."""
    diffs = []
    if isinstance(a, bool) or isinstance(b, bool) or not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
        if isinstance(a, dict) and isinstance(b, dict):
            for k in sorted(set(a) | set(b), key=str):
                if k not in a or k not in b:
                    diffs.append("%s/%s" % (path, k))
                else:
                    diffs.extend(compare_states(a[k], b[k], rtol, atol, "%s/%s" % (path, k)))
        elif isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                diffs.append(path + "[len]")
            else:
                for i, (x, y) in enumerate(zip(a, b)):
                    diffs.extend(compare_states(x, y, rtol, atol, "%s[%d]" % (path, i)))
        elif a != b or type(a) is not type(b):
            diffs.append(path or "/")
        return diffs
    if not (math.isfinite(a) and math.isfinite(b)) or not math.isclose(a, b, rel_tol=rtol, abs_tol=atol):
        diffs.append(path or "/")
    return diffs


def _unbounded(steps):
    return Limits(max_steps=steps, max_tokens=10 ** 9, max_seconds=10 ** 6, max_retries=0)


def _interrupted(workdir, total, resume_at, seed, drop=()):
    ckdir = Path(workdir)
    first = SyntheticTrainer(seed=seed, total_steps=total)
    r1 = run(first, total, _unbounded(resume_at), ckdir)
    second = SyntheticTrainer(seed=seed, total_steps=total)
    if drop:
        state, _, _ = ckpt_mod.load_latest(ckdir)
        second.load_state_dict(trainer_state(state), drop=drop)
        # grava o estado mutado como novo ponto de partida da sessão 2, em diretório próprio
        ckdir = ckdir.parent / (ckdir.name + "-mut")
        ckpt_mod.save_checkpoint(ckdir, second.state_dict())
    r2 = run(SyntheticTrainer(seed=seed, total_steps=total), total, _unbounded(total), ckdir)
    final_state = trainer_state(ckpt_mod.load_latest(ckdir)[0])
    return r1, r2, final_state


def resume_vs_continuous(total_steps=12, resume_at=5, seed=0, rtol=1e-12, atol=0.0, mutations=COMPONENTS):
    if not (0 < resume_at < total_steps):
        raise ValueError("exige 0 < resume_at < total_steps")
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cont = SyntheticTrainer(seed=seed, total_steps=total_steps)
        rc = run(cont, total_steps, _unbounded(total_steps), tmp / "continuous")
        state_a = cont.state_dict()
        r1, r2, state_b = _interrupted(tmp / "interrupted", total_steps, resume_at, seed)
        diffs = compare_states(state_a, state_b, rtol, atol)
        mutation_results = {}
        for comp in mutations:
            _, _, state_m = _interrupted(tmp / ("mut-" + comp), total_steps, resume_at, seed, drop=(comp,))
            mdiffs = compare_states(state_a, state_m, rtol, atol)
            mutation_results[comp] = {"detected": bool(mdiffs), "diverging_paths": mdiffs[:5]}
    undetected = sorted(c for c, r in mutation_results.items() if not r["detected"])
    checks = {
        "continuous_completed": rc["run_state"] == "COMPLETED",
        "session1_stopped_at_limit": r1["run_state"] == "BLOCKED" and r1["step"] == resume_at,
        "session2_resumed": r2["resumed_from"] == resume_at and r2["run_state"] == "COMPLETED",
        "resume_equals_continuous": not diffs,
        "all_mutations_detected": not undetected,
    }
    return {
        "schema_version": REPORT_SCHEMA,
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "params": {"total_steps": total_steps, "resume_at": resume_at, "seed": seed, "rtol": rtol, "atol": atol},
        "continuous_state_sha256": ckpt_mod.state_digest(state_a),
        "resumed_state_sha256": ckpt_mod.state_digest(state_b),
        "diverging_paths": diffs,
        "mutations": mutation_results,
        "undetected_mutations": undetected,
        "seconds": round(time.monotonic() - t0, 6),
    }
