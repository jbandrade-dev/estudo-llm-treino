"""Carga e validação do DatasetManifest v1: schema (subconjunto mínimo) mais regras procedurais."""

import json
from decimal import Decimal
import math
import re
from pathlib import Path, PurePosixPath, PureWindowsPath

from harness.schemas import minischema
from harness.schemas.validate import NONBLANK_PATTERN, PATH_MAX_LENGTH, PATH_PATTERNS, PROCEDURAL_PATTERNS, _norm_path

from .hashing import _no_constant, _no_duplicates, has_surrogate

SCHEMA_VERSION = "dataset_manifest/1"
SCHEMA_PATH = Path(__file__).resolve().parent / "dataset_manifest.v1.schema.json"
LICENSE_OK = {"verified", "not_applicable_synthetic"}
HOLDOUT_ROLES = {"test", "holdout", "stress"}
# RunManifest v1 não tem papel "stress": no bloco `dataset` ele sai como "holdout" (mesma guarda de acesso).
RUN_MANIFEST_ROLE = {"train": "train", "validation": "validation", "test": "test", "holdout": "holdout", "stress": "holdout"}
_WINDOWS_RESERVED = re.compile(r"^(con|prn|aux|nul|conin\$|conout\$|com[0-9]|lpt[0-9])(\..*)?$", re.IGNORECASE)
_INVALID_WIN_CHARS = re.compile(r'[\x00-\x1f<>:"/\\|?*]')


def _err(code, path, message):
    return {"code": code, "path": path, "message": message}


def load_schema():
    with open(SCHEMA_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def _finite_float(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("número não finito: %s" % token)
    return value


def load_manifest(path):
    """Lê o manifesto rejeitando chaves duplicadas e NaN/Infinity. Retorna (doc, erros)."""
    try:
        text = Path(path).read_bytes().decode("utf-8")
        doc = json.loads(text, object_pairs_hook=_no_duplicates, parse_constant=_no_constant, parse_float=_finite_float)
    except (OSError, ValueError, RecursionError) as exc:
        return None, [_err("E_INVALID_JSON", "/", str(exc))]
    if has_surrogate(doc):
        return None, [_err("E_INVALID_JSON", "/", "surrogate Unicode isolado no manifesto")]
    return doc, []


_NONBLANK = re.compile(PROCEDURAL_PATTERNS.get(NONBLANK_PATTERN, NONBLANK_PATTERN))


def _non_finite_or_blank(node, path, errors):
    """Procura float não finito em qualquer ponto (inclui extensões x-*)."""
    stack = [(node, path)]
    while stack:
        cur, where = stack.pop()
        if (isinstance(cur, float) and not math.isfinite(cur)) or (isinstance(cur, Decimal) and not cur.is_finite()):
            errors.append(_err("E_SCHEMA", where, "número não finito"))
        elif isinstance(cur, str) and any("\ud800" <= ch <= "\udfff" for ch in cur):
            errors.append(_err("E_SCHEMA", where, "surrogate Unicode isolado"))
        elif isinstance(cur, dict):
            for k in cur:
                if isinstance(k, str) and any("\ud800" <= ch <= "\udfff" for ch in k):
                    errors.append(_err("E_SCHEMA", where, "surrogate Unicode isolado em chave"))
            stack.extend((v, "%s/%s" % (where, k)) for k, v in cur.items())
        elif isinstance(cur, list):
            stack.extend((v, "%s/%d" % (where, i)) for i, v in enumerate(cur))


def discover_root(start):
    """Raiz do repositório (ancestral com .git) a partir de `start`; sem .git, o próprio diretório de `start`.

    Caminhos do manifesto são relativos à raiz do repositório, como em RunManifest e na auditoria de CI. Dados
    privados fora do Git continuam descritos por caminho relativo, resolvido contra a raiz que o chamador informar
    (`base_dir`).
    """
    start = Path(start).resolve()
    start = start if start.is_dir() else start.parent
    for cand in (start, *start.parents):
        if (cand / ".git").exists():
            return cand
    return start


def _path_patterns():
    return [re.compile(PROCEDURAL_PATTERNS.get(pat, pat)) for pat in PATH_PATTERNS]


_PATH_REGEXES = _path_patterns()


def safe_relative_path(value):
    """True se value é caminho POSIX relativo portátil. Mesma gramática de caminho do RunManifest (harness.schemas).

    Além dos PATH_* de harness.schemas.validate (aliases do Windows, dispositivos, ~N, espaço/ponto final), recusa
    drive, ADS, '..', '.', segmento em branco e caracteres inválidos do Windows.
    """
    if not isinstance(value, str) or not value or len(value) > PATH_MAX_LENGTH or "\\" in value or "\x00" in value:
        return False
    p = PurePosixPath(value)
    if p.is_absolute() or str(p) != value or not p.parts:
        return False
    wp = PureWindowsPath(value)
    if wp.drive or wp.root or wp.is_absolute():
        return False
    if not all(rx.search(value) for rx in _PATH_REGEXES):
        return False
    return all(
        part not in ("", ".", "..")
        and part.strip() != ""
        and not _WINDOWS_RESERVED.match(part.strip())
        and not _INVALID_WIN_CHARS.search(part)
        and not part.endswith((".", " "))
        for part in p.parts
    )


def validate_manifest(doc):
    """Lista de erros do manifesto (schema + regras cruzadas). Não lê arquivos de dados."""
    if not isinstance(doc, dict):
        return [_err("E_SCHEMA", "/", "manifesto não é objeto")]
    errors = []
    _non_finite_or_blank(doc, "", errors)
    errors += [_err("E_SCHEMA", v.path or "/", "%s: %s" % (v.keyword, v.message))
               for v in minischema.validate(doc, load_schema())]
    if errors:
        return errors
    for section in ("provenance", "license", "authorization"):
        for key, value in doc[section].items():
            if isinstance(value, str) and not _NONBLANK.search(value):
                errors.append(_err("E_SCHEMA", "/%s/%s" % (section, key), "texto em branco"))
    if errors:
        return errors
    prov, lic = doc["provenance"], doc["license"]
    if prov["kind"] == "synthetic":
        if lic["status"] != "not_applicable_synthetic":
            errors.append(_err("E_LICENSE_BLOCKED", "/license/status",
                               "dado sintético exige status not_applicable_synthetic com justificativa (status=%s)" % lic["status"]))
    else:
        if lic["status"] != "verified":
            errors.append(_err("E_LICENSE_BLOCKED", "/license/status",
                               "fonte externa sem licença verificada (status=%s) é bloqueada" % lic["status"]))
        elif not (lic.get("spdx") and lic.get("terms_url")):
            errors.append(_err("E_LICENSE_BLOCKED", "/license", "licença verificada exige spdx e terms_url"))
    excluded = doc.get("excluded")
    if excluded is not None and sum(excluded["reasons"].values()) != excluded["count"]:
        errors.append(_err("E_COUNT_MISMATCH", "/excluded", "excluded.count difere da soma de excluded.reasons"))
    splits = doc["splits"]
    names = [s["name"] for s in splits]
    if len(names) != len(set(names)):
        errors.append(_err("E_SPLITS", "/splits", "nomes de split repetidos"))
    paths = [_norm_path(s["path"]) for s in splits]
    if len(paths) != len(set(paths)):
        errors.append(_err("E_SPLITS", "/splits", "caminhos de split repetidos (comparados sem distinguir caixa)"))
    hashes = [s["sha256"] for s in splits]
    if len(hashes) != len(set(hashes)):
        errors.append(_err("E_SPLITS", "/splits", "mesmo sha256 em mais de um split (mesmos bytes sob papéis diferentes)"))
    if not any(s["role"] == "train" for s in splits):
        errors.append(_err("E_SPLITS", "/splits", "falta split com role=train"))
    if not any(s["role"] in HOLDOUT_ROLES for s in splits):
        errors.append(_err("E_SPLITS", "/splits", "falta split de test/holdout"))
    for i, s in enumerate(splits):
        if not safe_relative_path(s["path"]):
            errors.append(_err("E_PATH", "/splits/%d/path" % i, "caminho deve ser relativo, POSIX e sem '..'"))
        if s["records"] < 1:
            errors.append(_err("E_EMPTY_SPLIT", "/splits/%d/records" % i, "split vazio não é aceito"))
        if sum(s["classes"].values()) != s["records"]:
            errors.append(_err("E_COUNT_MISMATCH", "/splits/%d/classes" % i, "soma das classes difere de records"))
    if doc["split_unit"] == "group" and "group_key" not in doc:
        errors.append(_err("E_GROUP_MISSING", "/group_key", "split_unit=group exige group_key"))
    if doc["split_unit"] == "record" and "group_note" not in doc:
        errors.append(_err("E_GROUP_MISSING", "/group_note",
                           "split_unit=record exige group_note justificando a ausência de grupo/documento"))
    norm = doc.get("normalization")
    if norm is not None:
        fit = [s for s in splits if s["name"] == norm["fit_split"]]
        if not fit:
            errors.append(_err("E_NORMALIZATION", "/normalization/fit_split", "split inexistente"))
        elif fit[0]["role"] != "train":
            errors.append(_err("E_NORMALIZATION", "/normalization/fit_split", "normalização só pode ser ajustada no split de treino"))
        if not safe_relative_path(norm["stats_path"]):
            errors.append(_err("E_PATH", "/normalization/stats_path", "caminho deve ser relativo, POSIX e sem '..'"))
    return errors


def to_run_manifest_dataset(manifest_path):
    """Bloco `dataset` do RunManifest v1 a partir de um DatasetManifest válido (interface para #6/#8).

    manifest_sha256 é o SHA-256 dos bytes brutos do arquivo de manifesto. Os caminhos já são relativos à raiz do
    repositório, como o RunManifest exige.
    """
    from .hashing import sha256_file

    doc, errors = load_manifest(manifest_path)
    errors = errors or validate_manifest(doc)
    if errors:
        raise ValueError("manifesto inválido: %s" % errors[0]["message"])
    return {
        "revision": doc["revision"],
        "manifest_sha256": sha256_file(manifest_path),
        "files": [{"path": s["path"], "role": RUN_MANIFEST_ROLE[s["role"]], "sha256": s["sha256"]} for s in doc["splits"]],
        "holdout_used_for_training": False,
    }
