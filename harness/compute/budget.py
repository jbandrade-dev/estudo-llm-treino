"""Orçamento e autorização de job (Compute Budget / ADR-0004). Recusa, nunca ajusta para caber.

A autorização tem o formato do bloco `authorization` do RunManifest v1 (H01): source, gpu_authorized,
max_steps, max_tokens, max_seconds, max_retries, max_cost. O pedido de job (`compute_job/1`, provisório,
somente deste módulo) declara o que a corrida pretende consumir. Toda divergência vira erro com código
estável; nada é truncado ou corrigido silenciosamente.
"""

from .numbers import is_count, is_limit

JOB_SCHEMA = "compute_job/1"
DEVICES = ("cpu", "cuda", "kaggle")
GPU_DEVICES = ("cuda", "kaggle")
MODES = ("smoke", "train")
DTYPES = ("fp32", "fp16", "bf16")

# Tetos padrão seguros do Compute Budget. Podem ser reduzidos pela autorização, nunca ampliados por ela
# neste MVP (ampliar exige decisão humana registrada e nova versão).
CPU_SMOKE_MAX_SECONDS = 900          # CPU smoke <= 15 min
GPU_SMOKE_MAX_SECONDS = 1800         # GPU smoke <= 30 min
GPU_SMOKE_MAX_STEPS = 30             # GPU smoke <= 30 passos
MAX_RETRIES_CEILING = 1              # retry no máximo 1, após diagnóstico
MAX_COST_CEILING = 0                 # zero gasto pago

AUTH_COUNTS = ("max_steps", "max_tokens", "max_retries")
AUTH_LIMITS = ("max_seconds", "max_cost")
AUTH_FIELDS = ("source", "gpu_authorized") + AUTH_COUNTS + AUTH_LIMITS

# Pedido -> campo de autorização que o limita.
REQUEST_TO_AUTH = (("steps", "max_steps"), ("tokens", "max_tokens"), ("seconds", "max_seconds"),
                   ("retries", "max_retries"))

PLACEHOLDER_SOURCES = {"", "todo", "tbd", "n/a", "na", "none", "null", "-", "?", "placeholder", "xxx"}


def _err(code, field, message):
    return {"code": code, "field": field, "message": message}


def extract_authorization(doc):
    """Aceita o bloco `authorization` puro ou um RunManifest v1 inteiro. Devolve (auth|None, erros)."""
    if not isinstance(doc, dict):
        return None, [_err("E_NO_AUTHORIZATION", "authorization", "autorização ausente ou não é objeto")]
    if doc.get("schema_version") == "run_manifest/1":
        doc = doc.get("authorization")
        if not isinstance(doc, dict):
            return None, [_err("E_NO_AUTHORIZATION", "authorization", "RunManifest sem bloco authorization")]
    return doc, []


def validate_authorization(auth):
    """Estrutura e tetos de política da autorização. Lista de erros (vazia = válida)."""
    if auth is None:
        return [_err("E_NO_AUTHORIZATION", "authorization", "nenhuma autorização fornecida")]
    if not isinstance(auth, dict):
        return [_err("E_NO_AUTHORIZATION", "authorization", "autorização não é objeto")]
    errors = []
    unknown = sorted(k for k in auth if k not in AUTH_FIELDS and not str(k).startswith("x-"))
    for k in unknown:
        errors.append(_err("E_AUTH_FIELD", k, "campo desconhecido na autorização"))
    source = auth.get("source")
    if not isinstance(source, str) or source.strip().casefold() in PLACEHOLDER_SOURCES:
        errors.append(_err("E_NO_AUTHORIZATION", "source", "fonte da autorização ausente ou genérica"))
    if not isinstance(auth.get("gpu_authorized"), bool):
        errors.append(_err("E_AUTH_FIELD", "gpu_authorized", "gpu_authorized deve ser booleano"))
    for k in AUTH_COUNTS:
        if k not in auth:
            errors.append(_err("E_AUTH_FIELD", k, "limite obrigatório ausente"))
        elif not is_count(auth[k]):
            errors.append(_err("E_AUTH_FIELD", k, "deve ser inteiro >= 0"))
    for k in AUTH_LIMITS:
        if k not in auth:
            errors.append(_err("E_AUTH_FIELD", k, "limite obrigatório ausente"))
        elif not is_limit(auth[k]):
            errors.append(_err("E_AUTH_FIELD", k, "deve ser número finito >= 0"))
    if is_count(auth.get("max_retries")) and auth["max_retries"] > MAX_RETRIES_CEILING:
        errors.append(_err("E_RETRY_CEILING", "max_retries",
                           "retry máximo é %d (após diagnóstico)" % MAX_RETRIES_CEILING))
    if is_limit(auth.get("max_cost")) and auth["max_cost"] > MAX_COST_CEILING:
        errors.append(_err("E_PAID_COST", "max_cost", "gasto pago não autorizado neste MVP (teto 0)"))
    return errors


def validate_job(job):
    errors = []
    if not isinstance(job, dict):
        return [_err("E_JOB_FIELD", "job", "pedido de job ausente ou não é objeto")]
    if job.get("schema_version") != JOB_SCHEMA:
        errors.append(_err("E_JOB_FIELD", "schema_version", "esperado %s" % JOB_SCHEMA))
    known = {"schema_version", "run_id", "device", "mode", "steps", "tokens", "seconds", "retries", "dtype",
             "estimated_vram_bytes", "checkpoint_bytes", "checkpoints_kept", "measured_tokens_per_second"}
    for k in sorted(k for k in job if k not in known and not str(k).startswith("x-")):
        errors.append(_err("E_JOB_FIELD", k, "campo desconhecido no pedido"))
    if job.get("device") not in DEVICES:
        errors.append(_err("E_JOB_FIELD", "device", "device deve ser um de %s" % (DEVICES,)))
    if job.get("mode") not in MODES:
        errors.append(_err("E_JOB_FIELD", "mode", "mode deve ser um de %s" % (MODES,)))
    for k in ("steps", "tokens", "retries"):
        if not is_count(job.get(k)):
            errors.append(_err("E_JOB_FIELD", k, "obrigatório, inteiro >= 0"))
    if not is_limit(job.get("seconds")) or job.get("seconds") == 0:
        errors.append(_err("E_JOB_FIELD", "seconds", "obrigatório, número finito > 0"))
    if "dtype" in job and job["dtype"] not in DTYPES:
        errors.append(_err("E_JOB_FIELD", "dtype", "dtype deve ser um de %s" % (DTYPES,)))
    for k in ("estimated_vram_bytes", "checkpoint_bytes", "checkpoints_kept"):
        if k in job and not is_count(job[k]):
            errors.append(_err("E_JOB_FIELD", k, "inteiro >= 0"))
    if "measured_tokens_per_second" in job:
        v = job["measured_tokens_per_second"]
        if not is_limit(v) or v == 0:
            errors.append(_err("E_JOB_FIELD", "measured_tokens_per_second", "número finito > 0"))
    return errors


def check_budget(job, auth):
    """Decide ALLOW/REFUSED. Nunca devolve ALLOW se houver qualquer erro de estrutura ou de limite."""
    errors = validate_job(job) + validate_authorization(auth)
    if not errors:
        device, mode = job["device"], job["mode"]
        if device in GPU_DEVICES and auth["gpu_authorized"] is not True:
            errors.append(_err("E_GPU_NOT_AUTHORIZED", "gpu_authorized", "job GPU sem autorização de GPU"))
        for req, lim in REQUEST_TO_AUTH:
            if job[req] > auth[lim]:
                errors.append(_err("E_OVER_BUDGET", req, "%s=%s excede %s=%s" % (req, job[req], lim, auth[lim])))
        if mode == "smoke":
            ceiling = CPU_SMOKE_MAX_SECONDS if device == "cpu" else GPU_SMOKE_MAX_SECONDS
            if job["seconds"] > ceiling:
                errors.append(_err("E_SMOKE_CEILING", "seconds", "smoke %s limitado a %ss" % (device, ceiling)))
            if device in GPU_DEVICES and job["steps"] > GPU_SMOKE_MAX_STEPS:
                errors.append(_err("E_SMOKE_CEILING", "steps", "smoke GPU limitado a %d passos" % GPU_SMOKE_MAX_STEPS))
        if job.get("measured_tokens_per_second") and job["tokens"]:
            estimate = float(job["tokens"]) / float(job["measured_tokens_per_second"])
            if estimate > float(job["seconds"]):
                errors.append(_err("E_TIME_ESTIMATE", "seconds",
                                   "estimativa medida %.1fs excede o tempo pedido %ss" % (estimate, job["seconds"])))
    return {"status": "REFUSED" if errors else "ALLOW", "errors": errors}
