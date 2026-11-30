"""Auditoria de datasets contra o DatasetManifest v1.

Verifica, nesta ordem: manifesto, licença, hash/bytes/finais de linha dos bytes brutos, contagens, duplicata,
vazamento entre splits (id, texto exato, texto normalizado, grupo e quase-duplicata) e cobertura por classe.
Resultado OK não prova ausência de quase-duplicatas: a busca é probabilística (MinHash-LSH) e o relatório diz o método.
"""

import hashlib
import os
import random
import re
import stat
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path, PureWindowsPath

from . import contract
from .hashing import get_path, lf_normalized_sha256, line_endings, parse_jsonl, sha256_bytes

AUDITOR_VERSION = "engmath-data-audit/1"
STATUS_OK = "OK"
STATUS_FAIL = "FAIL"
DEFAULT_NEAR_THRESHOLD = 0.8
MAX_NEAR_PAIRS = 200_000
_NUM_PERM = 32
_BANDS = 8
_ROWS = _NUM_PERM // _BANDS
_PRIME = (1 << 61) - 1
_MASK64 = (1 << 64) - 1
_digits = re.compile(r"[0-9]+")
_spaces = re.compile(r"\s+")


def normalize_text(text):
    """Forma de comparação para vazamento (NÃO para treino): NFKC, minúsculas, dígitos -> '#', espaços colapsados."""
    return _spaces.sub(" ", _digits.sub("#", unicodedata.normalize("NFKC", text).lower())).strip()


def shingles(text, k=3):
    words = normalize_text(text).split(" ")
    if len(words) < k:
        return {" ".join(words)}
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def _hash64(s):
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "big")


_rng = random.Random(20261128)  # constantes fixas: o resultado não depende de PYTHONHASHSEED
_COEF = [(_rng.randrange(1, _PRIME), _rng.randrange(0, _PRIME)) for _ in range(_NUM_PERM)]


def minhash(shingle_set):
    hashes = [_hash64(s) for s in shingle_set]
    return tuple(min(((a * h + b) % _PRIME) & _MASK64 for h in hashes) for a, b in _COEF)


def jaccard(a, b):
    return len(a & b) / len(a | b) if (a or b) else 1.0


def _err(code, where, message):
    return {"code": code, "where": where, "message": message}


_INVALID_WIN_CHARS = frozenset('<>:"|?*')


def _read_safe_bytes(base, rel_path, where, errors, missing_label):
    if not isinstance(rel_path, str) or not rel_path or rel_path.startswith(("/", "\\")):
        errors.append(_err("E_PATH", where, "caminho relativo inválido: %r" % (rel_path,)))
        return None
    win = PureWindowsPath(rel_path)
    if ":" in rel_path or win.drive or win.root or any(c in _INVALID_WIN_CHARS or ord(c) < 32 for c in rel_path):
        errors.append(_err("E_PATH", where, "caminho relativo contém caracteres ou prefixo inválido: %s" % rel_path))
        return None
    parts = rel_path.replace("\\", "/").split("/")
    if any(p in ("", ".", "..") or p.endswith((" ", ".")) for p in parts):
        errors.append(_err("E_PATH", where, "caminho relativo contém segmento ou alias inválido: %s" % rel_path))
        return None
    base_path = Path(base)
    cur = base_path
    try:
        for part in parts:
            cur = cur / part
            if cur.is_symlink() or (hasattr(cur, "is_junction") and cur.is_junction()):
                errors.append(_err("E_PATH", where, "caminho contém link simbólico: %s" % rel_path))
                return None
        base_resolved = base_path.resolve(strict=True)
        resolved = cur.resolve(strict=True)
        st = cur.lstat()
        if not stat.S_ISREG(st.st_mode):
            errors.append(_err("E_PATH", where, "caminho não é arquivo regular: %s" % rel_path))
            return None
        if base_resolved not in resolved.parents or resolved.relative_to(base_resolved).parts != tuple(parts):
            errors.append(_err("E_PATH", where, "caminho escapa ou usa alias fora da base: %s" % rel_path))
            return None
        with resolved.open("rb") as fh:
            fst = os.fstat(fh.fileno())
            if not stat.S_ISREG(fst.st_mode) or (st.st_ino and fst.st_ino and (fst.st_dev, fst.st_ino) != (st.st_dev, st.st_ino)):
                errors.append(_err("E_PATH", where, "arquivo alterado durante validação: %s" % rel_path))
                return None
            return fh.read()
    except OSError as exc:
        errors.append(_err("E_MISSING_FILE", where, "%s: %s" % (missing_label, exc.strerror or exc)))
        return None


def _read_split(base, s, doc, errors, warnings):
    """Lê um split dos bytes brutos e compara com o manifesto. Retorna dict com registros ou None."""
    where = s["name"]
    data = _read_safe_bytes(base, s["path"], where, errors, "não foi possível ler %s" % (s["path"],))
    if data is None:
        return None
    observed = {"sha256": sha256_bytes(data), "bytes": len(data), "line_endings": line_endings(data)}
    if observed["sha256"] != s["sha256"]:
        errors.append(_err("E_HASH_MISMATCH", where, "sha256 dos bytes brutos difere do manifesto (observado %s)" % observed["sha256"]))
    if len(data) != s["bytes"]:
        errors.append(_err("E_SIZE_MISMATCH", where, "bytes observados %d, manifesto %d" % (len(data), s["bytes"])))
    le = observed["line_endings"]
    if le["kind"] == "mixed":
        errors.append(_err("E_LINE_ENDING_MIXED", where, "finais de linha mistos (lf=%d crlf=%d cr=%d)" % (le["lf"], le["crlf"], le["cr"])))
    elif le["kind"] not in ("none", s.get("line_ending", doc["serialization"]["line_ending"])):
        errors.append(_err("E_LINE_ENDING_MISMATCH", where, "arquivo é %s, manifesto declara %s" % (le["kind"], s.get("line_ending", doc["serialization"]["line_ending"]))))
    if le["crlf"] and "sha256_lf_normalized" in s:
        if lf_normalized_sha256(data) != s["sha256_lf_normalized"]:
            errors.append(_err("E_HASH_MISMATCH", where, "sha256_lf_normalized difere (equivalência semântica não confirmada)"))
    if le["bom"]:
        errors.append(_err("E_BOM", where, "arquivo começa com BOM UTF-8"))
    if data and not le["final_newline"]:
        errors.append(_err("E_FINAL_NEWLINE", where, "arquivo não termina com quebra de linha"))
    records, problems = parse_jsonl(data)
    errors.extend(_err(code, where, msg) for code, msg in problems if code != "E_BOM")
    if len(records) != s["records"]:
        errors.append(_err("E_COUNT_MISMATCH", where, "registros observados %d, manifesto %d" % (len(records), s["records"])))
    observed["records"] = len(records)
    return {"records": records, "observed": observed}


def _field(records, key, where, errors, kind, allowed_types=(str, int)):
    values = []
    for number, obj in records:
        found, value = get_path(obj, key)
        if not found or not isinstance(value, allowed_types) or isinstance(value, bool) or value == "":
            errors.append(_err("E_FIELD_MISSING", where, "linha %d sem %s '%s' válido" % (number, kind, key)))
            values.append(None)
        else:
            values.append(value)
    return values


def _near_duplicates(by_split, threshold):
    """Pares entre splits diferentes com Jaccard de shingles >= threshold (MinHash-LSH, depois verificação exata)."""
    sets = {}
    buckets = defaultdict(list)
    for name, items in by_split.items():
        for idx, text in enumerate(items):
            if text is None:
                continue
            sh = shingles(text)
            sets[(name, idx)] = sh
            sig = minhash(sh)
            for b in range(_BANDS):
                buckets[(b, sig[b * _ROWS:(b + 1) * _ROWS])].append((name, idx))
    pairs, checked, complete = {}, set(), True
    for members in buckets.values():
        if len(members) < 2:
            continue
        for x, y in combinations(members, 2):
            if x[0] == y[0]:
                continue
            pair_key = (x, y) if x < y else (y, x)
            if pair_key in checked:
                continue
            if len(checked) >= MAX_NEAR_PAIRS:
                complete = False
                break
            checked.add(pair_key)
            j = jaccard(sets[x], sets[y])
            if j >= threshold:
                pairs[pair_key] = j
        if not complete:
            break
    return pairs, len(checked), complete


def audit(manifest_path, base_dir=None):
    """Audita o manifesto e os arquivos que ele descreve (caminhos relativos a base_dir; padrão: raiz do repositório). Retorna o relatório (dict), sem lançar por dado ruim."""
    manifest_path = Path(manifest_path)
    base = Path(base_dir) if base_dir else contract.discover_root(manifest_path)
    report = {"auditor": AUDITOR_VERSION, "manifest": manifest_path.name, "status": STATUS_FAIL, "errors": [], "warnings": [],
              "splits": {}, "leakage": {}, "limitations": []}
    doc, load_errors = contract.load_manifest(manifest_path)
    errors = [_err(e["code"], e["path"], e["message"]) for e in (load_errors or contract.validate_manifest(doc))]
    report["errors"] = errors
    if errors:
        return report
    warnings = report["warnings"]
    prov = doc["provenance"]
    if not prov["origin_verified"]:
        warnings.append(_err("W_ORIGIN_UNVERIFIED", "provenance", "origem não comprovada; integridade vale só para os bytes descritos, não para a procedência"))
    id_key, text_key, class_key = doc["id_key"], doc["text_key"], doc["class_key"]
    group_key = doc.get("group_key")
    data = {}
    for s in doc["splits"]:
        got = _read_split(base, s, doc, errors, warnings)
        if got is None:
            continue
        recs = got["records"]
        ids = _field(recs, id_key, s["name"], errors, "id")
        texts = _field(recs, text_key, s["name"], errors, "texto", allowed_types=(str,))
        classes = _field(recs, class_key, s["name"], errors, "classe", allowed_types=(str,))
        groups = _field(recs, group_key, s["name"], errors, "grupo") if group_key else [None] * len(recs)
        counted = dict(sorted(Counter(c for c in classes if c is not None).items()))
        if None not in classes and counted != dict(sorted(s["classes"].items())):
            errors.append(_err("E_COUNT_MISMATCH", s["name"], "contagem por classe observada %s difere do manifesto %s" % (counted, s["classes"])))
        got.update(ids=ids, texts=texts, groups=groups, classes=counted, role=s["role"])
        report["splits"][s["name"]] = {**got["observed"], "role": s["role"], "classes": counted}
        data[s["name"]] = got
    for name, got in data.items():
        for label, values in (("id", got["ids"]), ("texto exato", got["texts"])):
            dup = [v for v, c in Counter(v for v in values if v is not None).items() if c > 1]
            if dup:
                errors.append(_err("E_DUP_ID" if label == "id" else "E_DUP_EXACT", name, "%d %s repetido(s) dentro do split" % (len(dup), label)))
    leak = report["leakage"] = {"exact_id": 0, "exact_text": 0, "normalized_text": 0, "group": 0, "near_duplicate_pairs": 0}
    for a, b in combinations(data, 2):
        pair = "%s|%s" % (a, b)
        da, db = data[a], data[b]
        for field, code, key in (("ids", "E_LEAK_ID", "exact_id"), ("texts", "E_LEAK_EXACT", "exact_text")):
            common = {v for v in da[field] if v is not None} & {v for v in db[field] if v is not None}
            if common:
                leak[key] += len(common)
                errors.append(_err(code, pair, "%d valor(es) em comum entre splits" % len(common)))
        na = defaultdict(set)
        for t in da["texts"]:
            if t is not None:
                na[normalize_text(t)].add(t)
        nb = defaultdict(set)
        for t in db["texts"]:
            if t is not None:
                nb[normalize_text(t)].add(t)
        extra = {k for k in na.keys() & nb.keys() if len(na[k] | nb[k]) > 1}
        if extra:
            leak["normalized_text"] += len(extra)
            errors.append(_err("E_LEAK_NORMALIZED", pair, "%d texto(s) iguais após normalização (caixa, dígitos, espaços)" % len(extra)))
        if group_key:
            common = {v for v in da["groups"] if v is not None} & {v for v in db["groups"] if v is not None}
            if common:
                leak["group"] += len(common)
                errors.append(_err("E_LEAK_GROUP", pair, "%d grupo(s)/documento(s) em mais de um split" % len(common)))
    threshold = (doc.get("dedup") or {}).get("near_threshold", DEFAULT_NEAR_THRESHOLD)
    pairs, checked, complete = _near_duplicates({n: g["texts"] for n, g in data.items()}, threshold)
    leak["near_duplicate_pairs"] = len(pairs)
    counts = Counter("%s|%s" % tuple(sorted((x[0], y[0]))) for x, y in pairs)
    for pair, n in sorted(counts.items()):
        errors.append(_err("E_LEAK_NEAR", pair, "%d par(es) de quase-duplicata (Jaccard de shingles >= %s) entre splits" % (n, threshold)))
    if not complete:
        errors.append(_err("E_NEAR_INCOMPLETE", "leakage", "busca de quase-duplicatas interrompida em %d pares verificados: resultado inconclusivo" % MAX_NEAR_PAIRS))
    report["near_duplicate_search"] = {"method": "minhash-lsh/word-3-shingle", "threshold": threshold, "pairs_verified": checked,
                                       "complete": complete, "probabilistic": True}
    report["limitations"].append("Ausência de duplicata exata, ou de pares acima do limiar, não prova ausência de quase-duplicatas; a busca é probabilística e depende do limiar.")
    for cls, minimum in ((doc.get("coverage") or {}).get("min_per_class") or {}).items():
        for name, got in data.items():
            if got["classes"].get(cls, 0) < minimum:
                errors.append(_err("E_COVERAGE", name, "classe %s tem %d (< mínimo %d)" % (cls, got["classes"].get(cls, 0), minimum)))
    norm = doc.get("normalization")
    if norm is not None:
        train = next((s for s in doc["splits"] if s["name"] == norm["fit_split"]), None)
        if train is None or train.get("role") != "train":
            errors.append(_err("E_NORMALIZATION", "normalization", "fit_split declarado não é um split de treino válido"))
        else:
            raw = _read_safe_bytes(base, norm["stats_path"], "normalization", errors, "stats ilegível")
            if raw is not None:
                if sha256_bytes(raw) != norm["stats_sha256"]:
                    errors.append(_err("E_HASH_MISMATCH", "normalization", "stats_sha256 difere dos bytes de stats_path"))
                else:
                    from .normalize import fit_train_stats, loads_stats
                    try:
                        stats = loads_stats(raw)
                    except ValueError as exc:
                        errors.append(_err("E_NORMALIZATION", "normalization", str(exc)))
                    else:
                        train_data = data.get(train["name"])
                        train_sha = train_data["observed"]["sha256"] if train_data is not None else None
                        if (
                            stats["fitted_on"] != "train"
                            or train_sha is None
                            or train_sha != train["sha256"]
                            or stats["source_sha256"] != train_sha
                            or stats["fields"].keys() != set(norm["fields"])
                        ):
                            errors.append(_err("E_NORMALIZATION", "normalization", "stats não foram ajustados só no split de treino declarado"))
                        else:
                            # Recompute from the already parsed, hash-checked train bytes.
                            # A resealed stats file is not evidence of its provenance.
                            try:
                                expected = fit_train_stats(
                                    [obj for _, obj in train_data["records"]],
                                    norm["fields"], role="train", source_sha256=train_sha,
                                )
                            except ValueError as exc:
                                errors.append(_err("E_NORMALIZATION", "normalization", str(exc)))
                            else:
                                if stats != expected:
                                    errors.append(_err("E_NORMALIZATION", "normalization",
                                                       "stats divergem do cálculo no treino declarado"))
    if any(s["role"] in contract.HOLDOUT_ROLES for s in doc["splits"]):
        report["limitations"].append("Selagem do holdout é por convenção (acesso via harness.data.access); não há controle de acesso do sistema de arquivos.")
    report["status"] = STATUS_FAIL if errors else STATUS_OK
    return report
