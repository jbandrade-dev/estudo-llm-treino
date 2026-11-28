"""Acesso a splits com verificação do hash bruto (falha fechada) e guarda do holdout.

Consumidores (#6, #8, #12, #14, #16, #17) devem abrir splits por aqui. purpose='train' em split test/holdout levanta
HoldoutAccessError; o avaliador usa purpose='evaluate'.
"""

from pathlib import Path

from . import contract
from .hashing import parse_jsonl, sha256_bytes

PURPOSES = ("train", "validate", "evaluate")


class DataContractError(Exception):
    pass


class HoldoutAccessError(DataContractError):
    pass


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
    if split["role"] in contract.HOLDOUT_ROLES and purpose == "train":
        raise HoldoutAccessError("split %s (%s) não pode ser usado para treino" % (name, split["role"]))
    if purpose == "train" and split["role"] != "train":
        raise DataContractError("purpose=train exige split com role=train")
    data = ((Path(base_dir) if base_dir else contract.discover_root(manifest_path)) / split["path"]).read_bytes()
    if sha256_bytes(data) != split["sha256"]:
        raise DataContractError("sha256 dos bytes brutos difere do manifesto: %s" % name)
    records, problems = parse_jsonl(data)
    if problems:
        raise DataContractError("JSONL inválido em %s: %s" % (name, problems[0][1]))
    if len(records) != split["records"]:
        raise DataContractError("contagem difere do manifesto em %s" % name)
    return [obj for _, obj in records]
