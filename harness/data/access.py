"""Acesso a splits com verificação do hash bruto (falha fechada) e guarda do holdout.

Consumidores (#6, #8, #12, #14, #16, #17) devem abrir splits por aqui. Apenas purpose='evaluate' pode acessar splits
test/holdout (outros purposes levantam HoldoutAccessError).
"""

import os
from pathlib import Path, PureWindowsPath
import stat

from . import audit as audit_mod
from . import contract
from .hashing import parse_jsonl, sha256_bytes

PURPOSES = ("train", "validate", "evaluate")
_WINDOWS_INVALID_CHARS = frozenset('<>:"/\\|?*')
_WINDOWS_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    | {"COM%d" % i for i in range(1, 10)}
    | {"LPT%d" % i for i in range(1, 10)}
)


class DataContractError(Exception):
    pass


class HoldoutAccessError(DataContractError):
    pass


def _validate_relative_path(raw_path):
    """Valida caminho relativo portátil e rejeita drives, ADS, escapes e aliases Windows."""
    if not isinstance(raw_path, str) or not raw_path:
        raise DataContractError("caminho de split inválido: %r" % (raw_path,))
    if not contract.safe_relative_path(raw_path):
        raise DataContractError("caminho de split fora da gramática portátil: %s" % raw_path)
    if "\\" in raw_path or ":" in raw_path or raw_path.startswith("/"):
        raise DataContractError("caminho de split deve ser relativo e seguro: %s" % raw_path)
    win_path = PureWindowsPath(raw_path)
    if win_path.drive or win_path.root or win_path.anchor or win_path.is_absolute():
        raise DataContractError("caminho de split com drive ou raiz não é permitido: %s" % raw_path)
    parts = raw_path.split("/")
    for seg in parts:
        if not seg or seg in (".", "..") or seg.endswith((" ", ".")):
            raise DataContractError("segmento inválido no caminho de split: %s" % raw_path)
        if any(ord(ch) < 32 or ord(ch) == 127 or ch in _WINDOWS_INVALID_CHARS for ch in seg):
            raise DataContractError("caractere inválido no caminho de split: %s" % raw_path)
        if seg.split(".", 1)[0].upper() in _WINDOWS_RESERVED_NAMES:
            raise DataContractError("nome reservado no caminho de split: %s" % raw_path)
    return tuple(parts)


def _is_reparse_or_symlink(st):
    if stat.S_ISLNK(st.st_mode):
        return True
    attrs = getattr(st, "st_file_attributes", 0)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    return bool(reparse_flag and (attrs & reparse_flag))


def _read_verified_split_bytes(root, rel_parts, name):
    """Confere ausência de symlinks e contenção na raiz, lendo os mesmos bytes validados."""
    try:
        resolved_root = root.resolve(strict=True)
    except OSError as exc:
        raise DataContractError("diretório raiz inacessível para %s: %s" % (name, exc)) from exc
    if not resolved_root.is_dir():
        raise DataContractError("diretório raiz inválido para %s: %s" % (name, root))

    cur = resolved_root
    for idx, part in enumerate(rel_parts):
        cur = cur / part
        try:
            lst = os.lstat(cur)
        except OSError as exc:
            raise DataContractError("arquivo de split inacessível (%s): %s" % (name, exc)) from exc
        if _is_reparse_or_symlink(lst):
            raise DataContractError("caminho de split contém symlink ou reparse point: %s" % name)
        expected_dir = idx < len(rel_parts) - 1
        if expected_dir and not stat.S_ISDIR(lst.st_mode):
            raise DataContractError("componente intermediário não é diretório em %s" % name)
        if not expected_dir and not stat.S_ISREG(lst.st_mode):
            raise DataContractError("split não é arquivo regular: %s" % name)

    try:
        resolved_target = cur.resolve(strict=True)
        rel_resolved = resolved_target.relative_to(resolved_root)
    except (OSError, ValueError) as exc:
        raise DataContractError("caminho de split escapa da raiz (%s): %s" % (name, exc)) from exc
    if resolved_target == resolved_root or tuple(os.path.normcase(p) for p in rel_resolved.parts) != tuple(
        os.path.normcase(p) for p in rel_parts
    ):
        raise DataContractError("alias ou escape detectado no caminho de split: %s" % name)

    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(cur, flags)
    except OSError as exc:
        raise DataContractError("falha ao abrir split %s: %s" % (name, exc)) from exc
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise DataContractError("split aberto não é arquivo regular: %s" % name)
        if lst.st_ino and fst.st_ino and (fst.st_dev, fst.st_ino) != (lst.st_dev, lst.st_ino):
            raise DataContractError("arquivo de split alterado entre validação e leitura: %s" % name)
        chunks = []
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)
    except OSError as exc:
        raise DataContractError("falha ao ler split %s: %s" % (name, exc)) from exc
    finally:
        os.close(fd)


read_verified_split_bytes = _read_verified_split_bytes


def open_split(manifest_path, name, *, purpose, base_dir=None):
    """Retorna a lista de registros do split `name`, depois de conferir manifesto, hash e parse estrito."""
    if purpose not in PURPOSES:
        raise DataContractError("purpose deve ser um de %s" % (PURPOSES,))
    manifest_path = Path(manifest_path)
    doc, errors = contract.load_manifest(manifest_path)
    errors = errors or contract.validate_manifest(doc)
    if errors:
        raise DataContractError("manifesto inválido: %s" % errors[0]["message"])
    split = next((s for s in doc["splits"] if s["name"] == name), None)
    if split is None:
        raise DataContractError("split inexistente: %s" % name)
    if split["role"] in contract.HOLDOUT_ROLES and purpose != "evaluate":
        action = "treino" if purpose == "train" else purpose
        raise HoldoutAccessError(
            "split %s (%s) não pode ser usado para %s; use purpose='evaluate'" % (name, split["role"], action)
        )
    allowed = {"train": ("train",), "validate": ("validation",), "evaluate": ("validation", "test", "holdout", "stress")}[purpose]
    if split["role"] not in allowed:
        raise DataContractError("purpose=%s exige split com role em %s (split %s é %s)" % (purpose, allowed, name, split["role"]))
    rel_parts = _validate_relative_path(split["path"])
    root = Path(base_dir) if base_dir else contract.discover_root(manifest_path)
    # Hashes brutos distintos não provam isolamento (LF->CRLF, espaços JSON): nenhum registro sai sem auditoria OK
    # do manifesto inteiro, calculada agora sobre os mesmos arquivos e hashes.
    report = audit_mod.audit(manifest_path, root)
    if report["status"] != audit_mod.STATUS_OK:
        first = report["errors"][0]
        raise DataContractError("auditoria do dataset reprovada (%s em %s): %s" % (first["code"], first["where"], first["message"]))
    data = _read_verified_split_bytes(root, rel_parts, name)
    if len(data) != split["bytes"]:
        raise DataContractError("tamanho em bytes difere do manifesto: %s" % name)
    if sha256_bytes(data) != split["sha256"]:
        raise DataContractError("sha256 dos bytes brutos difere do manifesto: %s" % name)
    records, problems = parse_jsonl(data)
    if problems:
        raise DataContractError("JSONL inválido em %s: %s" % (name, problems[0][1]))
    if len(records) != split["records"]:
        raise DataContractError("contagem difere do manifesto em %s" % name)
    return [obj for _, obj in records]
