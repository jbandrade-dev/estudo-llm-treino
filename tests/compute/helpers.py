"""Fixtures em código para tests/compute (sem rede, sem GPU, sem credencial real)."""

import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GB = 1024 ** 3

AUTH = {"source": "teste unitário: autorização sintética", "gpu_authorized": False, "max_steps": 30,
        "max_tokens": 10000, "max_seconds": 900, "max_retries": 1, "max_cost": 0}

CPU_JOB = {"schema_version": "compute_job/1", "device": "cpu", "mode": "smoke", "steps": 12, "tokens": 48,
           "seconds": 600, "retries": 1, "checkpoint_bytes": 4096, "checkpoints_kept": 2}

GPU_JOB = {"schema_version": "compute_job/1", "device": "cuda", "mode": "smoke", "steps": 20, "tokens": 8000,
           "seconds": 1200, "retries": 1, "dtype": "fp16", "estimated_vram_bytes": 4 * GB,
           "checkpoint_bytes": 100 * 1024 ** 2}


def auth(**over):
    a = copy.deepcopy(AUTH)
    a.update(over)
    return a


def job(base=CPU_JOB, **over):
    j = copy.deepcopy(base)
    for k, v in over.items():
        if v is _DEL:
            j.pop(k, None)
        else:
            j[k] = v
    return j


_DEL = object()
DEL = _DEL


class FakeCuda:
    def __init__(self, available=True, free=6 * GB, total=8 * GB, bf16=False, name="Fake RTX", count=1,
                 mem_error=None):
        self._a, self._free, self._total, self._bf16 = available, free, total, bf16
        self._name, self._count, self._mem_error = name, count, mem_error

    def is_available(self):
        return self._a

    def get_device_name(self, i):
        return self._name

    def device_count(self):
        return self._count

    def is_bf16_supported(self):
        return self._bf16

    def mem_get_info(self, i):
        if self._mem_error:
            raise self._mem_error
        return self._free, self._total


class FakeTorch:
    __version__ = "0.0-fake"

    class version:
        cuda = "12.x-fake"

    def __init__(self, **kw):
        self.cuda = FakeCuda(**kw)


GPU_ENV = {}  # ambiente sem marcas CPU-only
