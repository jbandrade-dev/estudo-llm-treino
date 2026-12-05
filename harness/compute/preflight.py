"""Preflight obrigatório antes de qualquer job (Compute Budget): orçamento + fatos do dispositivo.

Status do relatório (não é run_state nem review_verdict):
  PASS     — orçamento autorizado e ambiente medido comporta o job.
  REFUSED  — pedido inválido, sem autorização, acima do orçamento ou que não cabe (VRAM/disco/quota/tempo).
  BLOCKED  — ambiente não permite decidir/executar (credencial ausente, GPU/torch indisponível, quota ou
             medição desconhecida). Resolver fora do código e repetir o preflight.
REFUSED prevalece sobre BLOCKED: o pedido é inválido independentemente do ambiente. Todos os erros aparecem.
"""

from . import budget as budget_mod

REPORT_SCHEMA = "compute_preflight/1"
DISK_MARGIN_BYTES = 512 * 1024 ** 2   # folga para logs/temporários além dos checkpoints


def _err(code, field, message):
    return {"code": code, "field": field, "message": message}


def run_preflight(job, authorization, adapter):
    budget = budget_mod.check_budget(job, authorization)
    probe = adapter.probe()
    facts = probe["facts"]
    refused = list(budget["errors"])
    blocked = [dict(b, field="device") for b in probe["blockers"]]
    warnings = list(probe.get("warnings", []))

    job_ok = isinstance(job, dict) and not budget_mod.validate_job(job)
    if job_ok and job["device"] != adapter.device:
        refused.append(_err("E_DEVICE_MISMATCH", "device", "job pede %s, adaptador é %s" % (job["device"], adapter.device)))
        job_ok = False

    if job_ok:
        gpu = job["device"] in budget_mod.GPU_DEVICES
        # VRAM
        if gpu:
            need = job.get("estimated_vram_bytes")
            free = facts.get("vram_free_bytes")
            if need is None:
                refused.append(_err("E_VRAM_ESTIMATE_MISSING", "estimated_vram_bytes", "job GPU deve declarar VRAM estimada"))
            elif free is None:
                blocked.append(_err("E_VRAM_UNKNOWN", "vram_free_bytes", "VRAM livre não medida"))
            elif need > free:
                refused.append(_err("E_VRAM_INSUFFICIENT", "estimated_vram_bytes",
                                    "precisa %d bytes, livre %d" % (need, free)))
        # dtype (T4 = FP16; não presumir BF16)
        if job.get("dtype") == "bf16" and facts.get("bf16_supported") is not True:
            refused.append(_err("E_DTYPE_UNSUPPORTED", "dtype", "BF16 não suportado/confirmado; usar fp16"))
        # Disco para checkpoints
        ckpt = job.get("checkpoint_bytes")
        kept = job.get("checkpoints_kept", 2)
        disk = facts.get("disk_free_bytes")
        if ckpt is None:
            warnings.append(_err("W_CHECKPOINT_SIZE_UNKNOWN", "checkpoint_bytes", "tamanho de checkpoint não declarado"))
        elif disk is None:
            if adapter.device != "kaggle":
                blocked.append(_err("E_DISK_UNKNOWN", "disk_free_bytes", "espaço livre não medido"))
        else:
            need_disk = ckpt * (kept + 1) + DISK_MARGIN_BYTES  # +1: o novo é gravado antes de podar
            if need_disk > disk:
                refused.append(_err("E_DISK_INSUFFICIENT", "checkpoint_bytes",
                                    "precisa %d bytes para %d+1 checkpoints, livre %d" % (need_disk, kept, disk)))
        # Quota (Kaggle)
        quota = facts.get("quota_remaining_seconds")
        if adapter.device == "kaggle" and quota is not None and job["seconds"] > quota:
            refused.append(_err("E_QUOTA_EXCEEDED", "seconds", "pede %ss, quota restante %ss" % (job["seconds"], quota)))
        # Throughput: sem previsão fictícia
        if "measured_tokens_per_second" not in job:
            warnings.append(_err("W_NO_THROUGHPUT", "measured_tokens_per_second",
                                 "sem throughput medido; parada garantida só pelo limite de tempo"))

    status = "REFUSED" if refused else ("BLOCKED" if blocked else "PASS")
    report = {
        "schema_version": REPORT_SCHEMA,
        "status": status,
        "device": adapter.device,
        "errors": refused + blocked,
        "refused": refused,
        "blocked": blocked,
        "warnings": warnings,
        "facts": facts,
        "budget": budget["status"],
        "dry_run": True,
    }
    if status == "PASS":
        report["run_manifest_fragments"] = manifest_fragments(job, authorization, facts)
    return report


def manifest_fragments(job, authorization, facts):
    """Blocos `environment`, `hardware` e `authorization` do RunManifest v1 a partir do preflight aprovado."""
    env = {"python": facts.get("python") or "desconhecido", "platform": facts.get("platform") or job["device"]}
    if facts.get("torch"):
        env["packages"] = {"torch": facts["torch"]}
    hardware = {"device": "cpu" if job["device"] == "cpu" else "cuda"}
    desc = facts.get("gpu_name") or facts.get("accelerator")
    if desc:
        hardware["description"] = str(desc)
    auth = {k: authorization[k] for k in budget_mod.AUTH_FIELDS}
    return {"environment": env, "hardware": hardware, "authorization": auth}
