"""Checkpoint retomável: modelo, optimizer, scheduler, RNG e cursor de dados, com hash e escrita atômica.

Formato `engmath-checkpoint/1` (provisório, deste módulo): diretório `step-<NNNNNNNNN>/` com
`state.json` (JSON canônico, floats exatos via repr, sem NaN/Infinity), blobs opcionais (ex.: bytes de
`torch.save`) e `MANIFEST.json` com sha256 e tamanho de cada arquivo. A gravação ocorre em diretório
temporário e só então é renomeada (`os.replace`): um crash deixa no máximo um `.tmp-*`, que é ignorado.
Um checkpoint completo com hash divergente é corrupção: falha fechada, sem voltar silenciosamente a um
anterior. Os testes de compatibilidade resume vs contínuo estão em tests/compute/.
"""

import hashlib
import json
import os
import re
import shutil
import uuid
from pathlib import Path

FORMAT = "engmath-checkpoint/1"
REQUIRED_KEYS = ("step", "model", "optimizer", "scheduler", "rng", "cursor")
STEP_DIR_RE = re.compile(r"^step-(\d{9})$")
BLOB_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")
RESERVED = {"state.json", "MANIFEST.json"}


class CheckpointError(Exception):
    def __init__(self, code, message):
        super().__init__("%s: %s" % (code, message))
        self.code = code


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def canonical_json(obj):
    """Bytes determinísticos; recusa NaN/Infinity e tipos não JSON."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def state_digest(state):
    return _sha256(canonical_json(state))


def capture_python_rng(rng):
    """Estado de random.Random em forma JSON (listas)."""
    version, internal, gauss = rng.getstate()
    return {"kind": "python-random", "version": version, "internal": list(internal), "gauss_next": gauss}


def restore_python_rng(rng, data):
    if not isinstance(data, dict) or data.get("kind") != "python-random":
        raise CheckpointError("E_CKPT_RNG", "estado de RNG ausente ou de outro tipo")
    rng.setstate((data["version"], tuple(data["internal"]), data["gauss_next"]))


def _validate_state(state):
    if not isinstance(state, dict):
        raise CheckpointError("E_CKPT_STATE", "estado deve ser objeto")
    missing = [k for k in REQUIRED_KEYS if k not in state]
    if missing:
        raise CheckpointError("E_CKPT_MISSING_KEY", "chaves ausentes: %s" % ", ".join(missing))
    step = state["step"]
    if not isinstance(step, int) or isinstance(step, bool) or step < 0 or step > 999_999_999:
        raise CheckpointError("E_CKPT_STATE", "step deve ser inteiro 0..999999999")
    for k in REQUIRED_KEYS[1:]:
        if state[k] is None:
            raise CheckpointError("E_CKPT_MISSING_KEY", "componente %s é nulo" % k)


def save_checkpoint(root, state, blobs=None, keep_last=2):
    """Grava `state` (+ blobs) atomicamente em root/step-N. Devolve (path, manifest)."""
    _validate_state(state)
    if not isinstance(keep_last, int) or keep_last < 1:
        raise ValueError("keep_last >= 1")
    blobs = dict(blobs or {})
    for name, data in blobs.items():
        if not BLOB_NAME_RE.match(name) or name in RESERVED:
            raise CheckpointError("E_CKPT_BLOB", "nome de blob inválido: %r" % (name,))
        if not isinstance(data, (bytes, bytearray)):
            raise CheckpointError("E_CKPT_BLOB", "blob %s deve ser bytes" % name)
    try:
        state_bytes = canonical_json(state)
    except (TypeError, ValueError) as exc:
        raise CheckpointError("E_CKPT_STATE", "estado não serializável: %s" % exc)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    final = root / ("step-%09d" % state["step"])
    if final.exists():
        raise CheckpointError("E_CKPT_EXISTS", "%s já existe; checkpoints são imutáveis" % final.name)
    files = {"state.json": state_bytes}
    files.update({k: bytes(v) for k, v in blobs.items()})
    manifest = {"format": FORMAT, "step": state["step"], "state_sha256": _sha256(state_bytes),
                "files": {n: {"sha256": _sha256(d), "bytes": len(d)} for n, d in sorted(files.items())}}
    tmp = root / (".tmp-%s" % uuid.uuid4().hex)
    tmp.mkdir()
    try:
        for name, data in files.items():
            with open(tmp / name, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
        with open(tmp / "MANIFEST.json", "wb") as fh:
            fh.write(canonical_json(manifest))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    prune(root, keep_last)
    return final, manifest


def list_checkpoints(root):
    """Diretórios step-N completos (com MANIFEST), em ordem crescente de passo. Ignora .tmp-*."""
    root = Path(root)
    if not root.is_dir():
        return []
    found = []
    for child in root.iterdir():
        m = STEP_DIR_RE.match(child.name)
        if m and child.is_dir() and (child / "MANIFEST.json").is_file():
            found.append((int(m.group(1)), child))
    return [p for _, p in sorted(found)]


def prune(root, keep_last):
    ckpts = list_checkpoints(root)
    for old in ckpts[:-keep_last]:
        shutil.rmtree(old)


def load_checkpoint(path):
    """Lê e verifica um checkpoint. Devolve (state, blobs, manifest). Falha fechada em qualquer divergência."""
    path = Path(path)
    try:
        manifest = json.loads((path / "MANIFEST.json").read_bytes())
    except (OSError, ValueError) as exc:
        raise CheckpointError("E_CKPT_CORRUPT", "MANIFEST ilegível: %s" % type(exc).__name__)
    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
        raise CheckpointError("E_CKPT_FORMAT", "formato desconhecido: %r" % (manifest.get("format") if isinstance(manifest, dict) else None))
    files = manifest.get("files")
    if not isinstance(files, dict) or "state.json" not in files:
        raise CheckpointError("E_CKPT_CORRUPT", "MANIFEST sem state.json")
    present = {p.name for p in path.iterdir()} - {"MANIFEST.json"}
    if present != set(files):
        raise CheckpointError("E_CKPT_CORRUPT", "arquivos divergem do MANIFEST")
    data = {}
    for name, meta in files.items():
        raw = (path / name).read_bytes()
        if not isinstance(meta, dict) or len(raw) != meta.get("bytes") or _sha256(raw) != meta.get("sha256"):
            raise CheckpointError("E_CKPT_CORRUPT", "hash/tamanho divergente em %s" % name)
        data[name] = raw
    def _no_const(name):
        raise ValueError("constante %s" % name)
    try:
        state = json.loads(data["state.json"].decode("ascii"), parse_constant=_no_const)
    except ValueError as exc:
        raise CheckpointError("E_CKPT_CORRUPT", "state.json inválido: %s" % exc)
    _validate_state(state)
    if state["step"] != manifest.get("step") or STEP_DIR_RE.match(path.name) is None \
            or int(STEP_DIR_RE.match(path.name).group(1)) != state["step"]:
        raise CheckpointError("E_CKPT_CORRUPT", "passo diverge entre diretório, MANIFEST e estado")
    blobs = {k: v for k, v in data.items() if k != "state.json"}
    return state, blobs, manifest


def load_latest(root):
    """Último checkpoint verificado, ou None se não houver nenhum. Corrupção do último levanta erro."""
    ckpts = list_checkpoints(root)
    if not ckpts:
        return None
    return load_checkpoint(ckpts[-1])


def checkpoint_bytes(path):
    return sum(p.stat().st_size for p in Path(path).iterdir() if p.is_file())


# --- Ponte com checkpoints do HF Trainer (train_kaggle.py usa save_strategy="steps") -----------------
# Não altera o script do 01: apenas verifica se um diretório checkpoint-N do Trainer contém tudo o que um
# resume exato exige e gera um manifesto com hashes. Nomes conforme transformers.Trainer._save_checkpoint.
HF_REQUIRED = {
    "optimizer": ("optimizer.pt",),
    "scheduler": ("scheduler.pt",),
    "cursor": ("trainer_state.json",),           # global_step/epoch; o sampler é reposicionado pelo Trainer
    "model": ("adapter_model.safetensors", "adapter_model.bin", "model.safetensors", "pytorch_model.bin"),
}
HF_RNG_RE = re.compile(r"^rng_state(_\d+)?\.pth$")
HF_DIR_RE = re.compile(r"^checkpoint-(\d+)$")


def verify_hf_checkpoint(path):
    """Relatório {status: PASS|FAIL, missing, step, files{nome: sha256, bytes}}. Não importa torch."""
    path = Path(path)
    report = {"format": "hf-trainer-checkpoint", "path_name": path.name, "status": "FAIL", "missing": [],
              "step": None, "files": {}}
    if not path.is_dir():
        report["missing"].append("diretório")
        return report
    names = {p.name for p in path.iterdir() if p.is_file()}
    for component, options in HF_REQUIRED.items():
        if not any(o in names for o in options):
            report["missing"].append(component)
    if not any(HF_RNG_RE.match(n) for n in names):
        report["missing"].append("rng")
    m = HF_DIR_RE.match(path.name)
    if "trainer_state.json" in names:
        try:
            ts = json.loads((path / "trainer_state.json").read_text(encoding="utf-8"))
            report["step"] = ts.get("global_step")
        except (OSError, ValueError):
            report["missing"].append("cursor(trainer_state ilegível)")
    if m and report["step"] is not None and int(m.group(1)) != report["step"]:
        report["missing"].append("cursor(global_step diverge do nome)")
    for name in sorted(names):
        raw = (path / name).read_bytes()
        report["files"][name] = {"sha256": _sha256(raw), "bytes": len(raw)}
    if not report["missing"]:
        report["status"] = "PASS"
    return report
