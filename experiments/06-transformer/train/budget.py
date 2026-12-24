"""Ligação com o Compute Budget da #8: pedido `compute_job/1` e decisão ALLOW/REFUSED antes de treinar."""
from __future__ import annotations

import json
from pathlib import Path

from harness.compute import budget as hb
from harness.compute.runner import Limits


class BudgetRefused(RuntimeError):
    def __init__(self, decision):
        super().__init__("orçamento recusado: %s" % "; ".join(e["code"] + " " + e["field"] for e in decision["errors"]))
        self.decision = decision


def load_authorization(path) -> dict:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    auth, errors = hb.extract_authorization(doc)
    if errors:
        raise BudgetRefused({"status": "REFUSED", "errors": errors})
    return auth


def make_job(*, device: str, mode: str, steps: int, tokens_per_step: int, seconds: float, retries: int = 0,
             dtype: str = "fp32", run_id: str | None = None) -> dict:
    job = {"schema_version": hb.JOB_SCHEMA, "device": device, "mode": mode, "steps": steps,
           "tokens": steps * tokens_per_step, "seconds": seconds, "retries": retries, "dtype": dtype}
    if run_id:
        job["run_id"] = run_id
    return job


def require_allow(job: dict, auth: dict) -> Limits:
    """Recusa (exceção) se o pedido não couber na autorização; senão devolve os limites do pedido."""
    decision = hb.check_budget(job, auth)
    if decision["status"] != "ALLOW":
        raise BudgetRefused(decision)
    # O runner aplica o pedido (que já cabe na autorização) ao consumo acumulado da corrida.
    return Limits(job["steps"], job["tokens"], job["seconds"], job["retries"])
