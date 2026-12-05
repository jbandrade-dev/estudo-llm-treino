"""Preenche os campos calculados (sha256, bytes, records, classes) de um manifesto-modelo.

Nunca escreve nos arquivos de dados e não normaliza finais de linha: registra o que os bytes são.
"""

import json
from collections import Counter
from pathlib import Path

from . import access, contract
from .hashing import get_path, lf_normalized_sha256, line_endings, parse_jsonl, sha256_bytes

COMPUTED = ("sha256", "sha256_lf_normalized", "bytes", "records", "classes")


def fill_manifest(template, base_dir):
    """template: dict com splits [{name, role, path}]. Retorna novo dict com os campos calculados dos bytes (path relativo a base_dir)."""
    out = json.loads(json.dumps(template))
    if not isinstance(out, dict) or not isinstance(out.get("splits"), list) or not isinstance(out.get("class_key"), str):
        raise ValueError("modelo inválido: esperado objeto com class_key e splits")
    class_key = out["class_key"]
    root = Path(base_dir)
    for s in out["splits"]:
        if not isinstance(s, dict) or not contract.safe_relative_path(s.get("path")):
            raise ValueError("caminho de split inválido ou fora da raiz: %r" % (s.get("path") if isinstance(s, dict) else s,))
        try:  # mesma leitura segura de open_split: sem symlink/junction em nenhum componente, identidade conferida
            data = access.read_verified_split_bytes(root, tuple(s["path"].split("/")), s.get("name", s["path"]))
        except access.DataContractError as exc:
            raise ValueError(str(exc)) from exc
        records, problems = parse_jsonl(data)
        if problems:
            raise ValueError("%s: %s" % (s["path"], problems[0][1]))
        classes_seen = []
        for _, o in records:
            found, value = get_path(o, class_key)
            if not found or not isinstance(value, str) or not value.strip():
                raise ValueError("%s: registro sem %s válido" % (s["path"], class_key))
            classes_seen.append(value)
        s["sha256"] = sha256_bytes(data)
        s["bytes"] = len(data)
        s["records"] = len(records)
        s["classes"] = dict(sorted(Counter(classes_seen).items()))
        kind = line_endings(data)["kind"]
        if kind in ("lf", "crlf"):
            s["line_ending"] = kind  # serialização efetiva do arquivo, observada nos bytes
        else:
            s.pop("line_ending", None)
        if line_endings(data)["crlf"]:
            s["sha256_lf_normalized"] = lf_normalized_sha256(data)
        else:
            s.pop("sha256_lf_normalized", None)
    return out


def dumps_manifest(doc):
    """Serialização portátil: UTF-8, LF, chaves ordenadas, indentação 2, quebra final."""
    return (json.dumps(doc, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
