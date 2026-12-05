"""Adaptadores de dispositivo (CPU, CUDA, Kaggle), somente leitura/dry-run.

Cada adaptador implementa `probe()` e devolve fatos medidos + bloqueios. Nenhum adaptador lança job,
chama rede, lê conteúdo de credencial ou aloca GPU além da consulta de memória (`mem_get_info`). O
adaptador Kaggle só verifica a *presença* de credencial (nome de variável/arquivo), nunca o valor, e não
executa `kaggle`: `execute()` levanta `DryRunOnly`.
"""

import importlib
import os
import platform
import shutil
import sys
from pathlib import Path


class DryRunOnly(RuntimeError):
    """Execução remota/GPU não existe neste MVP."""


def _block(code, message):
    return {"code": code, "message": message}


def _disk_free(path):
    try:
        return shutil.disk_usage(str(path)).free
    except OSError:
        return None


def _base_facts(workdir):
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "disk_free_bytes": _disk_free(workdir),
    }


def cpu_disabled_by_env(env):
    """CI e máquinas sem GPU marcam CPU-only; um adaptador GPU respeita e bloqueia."""
    return (env.get("ENGMATH_CPU_ONLY") == "1" or env.get("FORCE_CPU") == "1"
            or env.get("CUDA_VISIBLE_DEVICES", None) == "")


class CPUAdapter:
    device = "cpu"

    def __init__(self, workdir=".", disk_free=None):
        self.workdir = workdir
        self._disk_free = disk_free

    def probe(self):
        facts = _base_facts(self.workdir)
        if self._disk_free is not None:
            facts["disk_free_bytes"] = self._disk_free
        facts.update({"device": "cpu", "cpu_count": os.cpu_count(), "vram_free_bytes": None,
                      "vram_measured": False})
        return {"device": "cpu", "facts": facts, "blockers": [], "warnings": []}

    def execute(self, *_a, **_k):
        raise DryRunOnly("CPUAdapter não executa jobs; use harness.compute.runner localmente")


class CudaAdapter:
    """GPU0 local via torch. `torch_module` e `env` são injetáveis (testes usam um torch falso)."""

    device = "cuda"

    def __init__(self, workdir=".", env=None, torch_module=None, disk_free=None, importer=None):
        self.workdir = workdir
        self.env = os.environ if env is None else env
        self._torch = torch_module
        self._disk_free = disk_free
        self._importer = importer or importlib.import_module

    def _import_torch(self):
        if self._torch is not None:
            return self._torch
        return self._importer("torch")

    def probe(self):
        facts = _base_facts(self.workdir)
        if self._disk_free is not None:
            facts["disk_free_bytes"] = self._disk_free
        facts.update({"device": "cuda", "gpu_index": 0, "torch": None, "cuda": None, "gpu_name": None,
                      "bf16_supported": None, "vram_free_bytes": None, "vram_total_bytes": None,
                      "vram_measured": False})
        blockers, warnings = [], []
        if cpu_disabled_by_env(self.env):
            blockers.append(_block("E_DEVICE_DISABLED", "ambiente marcado CPU-only (ENGMATH_CPU_ONLY/FORCE_CPU/"
                                                        "CUDA_VISIBLE_DEVICES vazio)"))
            return {"device": "cuda", "facts": facts, "blockers": blockers, "warnings": warnings}
        try:
            torch = self._import_torch()
        except ImportError:
            blockers.append(_block("E_TORCH_MISSING", "torch não instalado"))
            return {"device": "cuda", "facts": facts, "blockers": blockers, "warnings": warnings}
        facts["torch"] = str(getattr(torch, "__version__", None))
        facts["cuda"] = getattr(getattr(torch, "version", None), "cuda", None)
        try:
            available = bool(torch.cuda.is_available())
        except Exception as exc:  # driver quebrado também é bloqueio, não crash
            available = False
            warnings.append(_block("W_CUDA_PROBE", "torch.cuda.is_available falhou: %s" % type(exc).__name__))
        if not available:
            blockers.append(_block("E_DEVICE_UNAVAILABLE", "CUDA indisponível"))
            return {"device": "cuda", "facts": facts, "blockers": blockers, "warnings": warnings}
        try:
            facts["gpu_name"] = str(torch.cuda.get_device_name(0))
            facts["device_count"] = int(torch.cuda.device_count())
            facts["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
            free, total = torch.cuda.mem_get_info(0)
            facts["vram_free_bytes"], facts["vram_total_bytes"] = int(free), int(total)
            facts["vram_measured"] = True
        except Exception as exc:
            blockers.append(_block("E_VRAM_UNKNOWN", "falha ao medir GPU0: %s" % type(exc).__name__))
        if facts.get("device_count", 1) > 1:
            warnings.append(_block("W_MULTI_GPU", "mais de uma GPU visível; só GPU0 é medida e usada até benchmark"))
        return {"device": "cuda", "facts": facts, "blockers": blockers, "warnings": warnings}

    def execute(self, *_a, **_k):
        raise DryRunOnly("CudaAdapter não lança jobs; preflight apenas")


# Locais conhecidos de credencial do Kaggle CLI. Só existência é verificada.
KAGGLE_ENV_SINGLE = ("KAGGLE_API_TOKEN",)
KAGGLE_ENV_PAIR = ("KAGGLE_USERNAME", "KAGGLE_KEY")
KAGGLE_FILES = (".kaggle/kaggle.json", ".kaggle/access_token", ".config/kaggle/kaggle.json",
                ".config/kaggle/access_token")

# Nominal do Compute Budget, não medido: T4 16 GB por GPU; VRAM não soma entre GPUs.
KAGGLE_T4_NOMINAL_VRAM = 16 * 1024 ** 3


class KaggleAdapter:
    """Dry-run do Kaggle. Quota restante é informada pelo operador (o CLI não a expõe de forma estável)."""

    device = "kaggle"

    def __init__(self, env=None, home=None, quota_remaining_seconds=None, accelerator="NvidiaTeslaT4"):
        self.env = os.environ if env is None else env
        self.home = Path.home() if home is None else Path(home)
        self.quota_remaining_seconds = quota_remaining_seconds
        self.accelerator = accelerator

    def credential_source(self):
        """Nome (não valor) da primeira fonte de credencial presente, ou None."""
        for name in KAGGLE_ENV_SINGLE:
            if self.env.get(name):
                return "env:" + name
        if all(self.env.get(n) for n in KAGGLE_ENV_PAIR):
            return "env:" + "+".join(KAGGLE_ENV_PAIR)
        config_dir = self.env.get("KAGGLE_CONFIG_DIR")
        candidates = [Path(config_dir) / "kaggle.json", Path(config_dir) / "access_token"] if config_dir else []
        candidates += [self.home / rel for rel in KAGGLE_FILES]
        for path in candidates:
            try:
                if path.is_file():
                    return "file:" + path.name
            except OSError:
                continue
        return None

    def probe(self):
        source = self.credential_source()
        facts = {"device": "kaggle", "accelerator": self.accelerator, "credential_present": source is not None,
                 "credential_source": source, "quota_remaining_seconds": self.quota_remaining_seconds,
                 "vram_free_bytes": KAGGLE_T4_NOMINAL_VRAM if self.accelerator == "NvidiaTeslaT4" else None,
                 "vram_measured": False, "bf16_supported": False if self.accelerator == "NvidiaTeslaT4" else None,
                 "disk_free_bytes": None}
        blockers = []
        warnings = [_block("W_VRAM_NOMINAL", "VRAM nominal (T4 16 GB/GPU, não soma); medir com CudaAdapter "
                                             "dentro do kernel antes de treinar"),
                    _block("W_DISK_UNVERIFIED", "disco do kernel não medido no dry-run; medir dentro do kernel")]
        if source is None:
            blockers.append(_block("E_CREDENTIAL_MISSING", "credencial Kaggle ausente (nenhuma variável ou arquivo "
                                                           "conhecido); configure fora do repositório"))
        if self.quota_remaining_seconds is None:
            blockers.append(_block("E_QUOTA_UNKNOWN", "quota GPU restante não informada (--quota-seconds)"))
        return {"device": "kaggle", "facts": facts, "blockers": blockers, "warnings": warnings}

    def execute(self, *_a, **_k):
        raise DryRunOnly("KaggleAdapter é dry-run: push/upload continuam manuais via scripts/kaggle_ops.py "
                         "com autorização")


def make_adapter(device, **kwargs):
    if device == "cpu":
        return CPUAdapter(workdir=kwargs.get("workdir", "."))
    if device == "cuda":
        return CudaAdapter(workdir=kwargs.get("workdir", "."), env=kwargs.get("env"))
    if device == "kaggle":
        return KaggleAdapter(env=kwargs.get("env"), quota_remaining_seconds=kwargs.get("quota_remaining_seconds"))
    raise ValueError("device desconhecido: %r" % (device,))
