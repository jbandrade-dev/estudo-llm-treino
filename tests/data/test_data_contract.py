"""Testes do contrato de dados D01 (issue #5). CPU, sem rede, só fixtures sintéticas."""

import copy
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from harness.data import access, audit, build, cli, contract, hashing, normalize  # noqa: E402
from harness.schemas import validate as run_validate  # noqa: E402

FIX = Path(__file__).resolve().parent / "fixtures" / "synthetic_v1"


def codes(report):
    return {e["code"] for e in report["errors"]}


class Workdir(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        for p in FIX.iterdir():
            shutil.copy(p, self.dir / p.name)
        self.repo_template = json.loads((FIX / "manifest.template.json").read_text(encoding="utf-8"))
        # Cópia de trabalho: caminhos relativos à própria pasta temporária (base_dir=self.dir)
        self.template = copy.deepcopy(self.repo_template)
        for sp in self.template["splits"]:
            sp["path"] = Path(sp["path"]).name
        self.template["normalization"]["stats_path"] = Path(self.template["normalization"]["stats_path"]).name
        self.write_manifest(build.fill_manifest(self.template, self.dir))

    def write_manifest(self, doc):
        (self.dir / "manifest.json").write_bytes(build.dumps_manifest(doc))

    def base_doc(self):
        return json.loads((self.dir / "manifest.json").read_text(encoding="utf-8"))

    def audit_dir(self):
        return audit.audit(self.dir / "manifest.json", self.dir)

    def rows(self, name):
        return [o for _, o in hashing.parse_jsonl((self.dir / (name + ".jsonl")).read_bytes())[0]]

    def write_rows(self, name, rows, eol="\n"):
        text = "".join(json.dumps(r, ensure_ascii=False) + eol for r in rows)
        (self.dir / (name + ".jsonl")).write_bytes(text.encode("utf-8"))

    def seal(self, template=None, drop_normalization=True):
        """Recalcula os campos calculados e grava manifest.json; retorna o relatório da auditoria."""
        t = copy.deepcopy(template or self.template)
        if drop_normalization:
            t.pop("normalization", None)
        self.write_manifest(build.fill_manifest(t, self.dir))
        return self.audit_dir()

    def audit_raw(self, doc):
        self.write_manifest(doc)
        return self.audit_dir()


class FixtureTests(Workdir):
    def test_committed_fixture_passes(self):
        report = audit.audit(FIX / "manifest.json")
        self.assertEqual(report["status"], "OK", report["errors"])
        self.assertEqual(report["leakage"]["near_duplicate_pairs"], 0)
        self.assertTrue(report["near_duplicate_search"]["complete"])
        self.assertTrue(any("quase-duplicatas" in lim for lim in report["limitations"]))

    def test_audit_is_deterministic(self):
        self.assertEqual(audit.audit(FIX / "manifest.json"), audit.audit(FIX / "manifest.json"))

    def test_manifest_is_reproducible_byte_for_byte(self):
        filled = build.fill_manifest(self.repo_template, ROOT)
        self.assertEqual(build.dumps_manifest(filled), (FIX / "manifest.json").read_bytes())

    def test_fixtures_are_portable_lf_utf8(self):
        for p in FIX.iterdir():
            data = p.read_bytes()
            self.assertNotIn(b"\r", data, p.name)
            self.assertTrue(data.endswith(b"\n"), p.name)
        self.assertEqual((FIX.parent / ".gitattributes").read_text(encoding="utf-8").splitlines()[-1], "* -text")

    def test_no_private_paths_or_secrets_in_fixtures(self):
        blob = b"".join(p.read_bytes() for p in FIX.iterdir()).lower()
        for needle in (b"c:\\", b"d:\\", b"/home/", b"/users/", b"token", b"password", b"secret"):
            self.assertNotIn(needle, blob)


class IntegrityTests(Workdir):
    def test_tampered_bytes_fail_hash(self):
        p = self.dir / "test.jsonl"
        p.write_bytes(p.read_bytes().replace(b"Cabideiro", b"Cabideira"))  # mesmo tamanho
        report = self.audit_dir()
        self.assertIn("E_HASH_MISMATCH", codes(report))
        self.assertNotIn("E_SIZE_MISMATCH", codes(report))

    def test_crlf_conversion_is_detected_not_silently_normalized(self):
        data = (self.dir / "train.jsonl").read_bytes()
        (self.dir / "train.jsonl").write_bytes(data.replace(b"\n", b"\r\n"))
        report = self.audit_dir()
        self.assertTrue({"E_HASH_MISMATCH", "E_LINE_ENDING_MISMATCH", "E_SIZE_MISMATCH"} <= codes(report))

    def test_declared_crlf_is_accepted_and_semantic_hash_is_separate(self):
        for name in ("train", "val", "test"):
            self.write_rows(name, self.rows(name), eol="\r\n")
        t = copy.deepcopy(self.template)
        t["serialization"]["line_ending"] = "crlf"
        report = self.seal(t)
        self.assertEqual(report["status"], "OK", report["errors"])
        doc = json.loads((self.dir / "manifest.json").read_text(encoding="utf-8"))
        train = doc["splits"][0]
        raw = (self.dir / "train.jsonl").read_bytes()
        self.assertEqual(train["sha256"], hashing.sha256_bytes(raw))
        self.assertNotEqual(train["sha256"], train["sha256_lf_normalized"])
        self.assertEqual(train["sha256_lf_normalized"], hashing.sha256_file(FIX / "train.jsonl"))
        # o hash LF-normalizado nunca substitui o bruto
        doc["splits"][0]["sha256"] = train["sha256_lf_normalized"]
        self.assertIn("E_HASH_MISMATCH", codes(self.audit_raw(doc)))

    def test_per_file_effective_serialization_is_recorded(self):
        self.write_rows("val", self.rows("val"), eol="\r\n")  # só um arquivo CRLF
        report = self.seal()
        self.assertEqual(report["status"], "OK", report["errors"])
        doc = self.base_doc()
        self.assertEqual([s["line_ending"] for s in doc["splits"]], ["lf", "crlf", "lf"])
        self.assertIn("sha256_lf_normalized", doc["splits"][1])
        self.assertNotIn("sha256_lf_normalized", doc["splits"][0])

    def test_mixed_line_endings_fail(self):
        p = self.dir / "val.jsonl"
        lines = p.read_bytes().split(b"\n")
        p.write_bytes(b"\r\n".join(lines[:1]) + b"\r\n" + b"\n".join(lines[1:]))
        self.assertIn("E_LINE_ENDING_MIXED", codes(self.seal()))

    def test_missing_file_bom_blank_line_and_bad_json(self):
        (self.dir / "val.jsonl").unlink()
        self.assertIn("E_MISSING_FILE", codes(self.audit_dir()))
        self.write_rows("val", self.rows("test"))
        doc = build.fill_manifest(self.template, self.dir)
        with_bom = hashing.BOM + (self.dir / "val.jsonl").read_bytes()
        (self.dir / "val.jsonl").write_bytes(with_bom)
        doc["splits"][1].update(sha256=hashing.sha256_bytes(with_bom), bytes=len(with_bom))
        doc.pop("normalization")
        self.assertIn("E_BOM", codes(self.audit_raw(doc)))
        (self.dir / "val.jsonl").write_bytes(with_bom[3:] + b"\n")  # linha em branco
        with self.assertRaises(ValueError):  # fill recusa dado ruim em vez de selar
            build.fill_manifest(self.template, self.dir)
        (self.dir / "val.jsonl").write_bytes(b'{"id": "a", "id": "b"}\n')
        _, problems = hashing.parse_jsonl((self.dir / "val.jsonl").read_bytes())
        self.assertEqual(problems[0][0], "E_INVALID_JSON")

    def test_overflowing_json_numbers_are_rejected_not_turned_into_inf(self):
        for blob in (b'{"x": 1e999}\n', b'{"x": -1e999}\n', b'{"x": [1e400]}\n'):
            records, problems = hashing.parse_jsonl(blob)
            self.assertEqual(records, [], blob)
            self.assertEqual(problems[0][0], "E_INVALID_JSON", blob)
        records, problems = hashing.parse_jsonl(b'{"x": 1e300, "y": 3}\n')
        self.assertEqual((len(records), problems), (1, []))
        good = json.loads((FIX / "train_stats.json").read_text(encoding="utf-8"))
        self.assertEqual(normalize.loads_stats(normalize.dumps_stats(good))["n"], 12)  # payload válido passa
        text = (FIX / "train_stats.json").read_text(encoding="utf-8")
        for bad in ("1e999", "NaN", "Infinity", "-Infinity"):
            payload = text.replace('"mean": 675.0', '"mean": %s' % bad).encode("utf-8")
            self.assertNotEqual(payload, text.encode("utf-8"), bad)
            with self.assertRaises(normalize.NormalizationError, msg=bad):
                normalize.loads_stats(payload)

    def test_record_and_class_counts_checked_against_manifest(self):
        doc = self.base_doc()
        doc["splits"][0]["records"] = 11
        doc["splits"][0]["classes"]["reject"] = 3
        found = codes(self.audit_raw(doc))
        self.assertIn("E_COUNT_MISMATCH", found)


class LeakageTests(Workdir):
    def leaked(self, mutate):
        test, train = self.rows("test"), self.rows("train")
        mutate(test, train)
        self.write_rows("test", test)
        self.write_rows("train", train)
        return codes(self.seal())

    def test_exact_id_and_text_leak(self):
        found = self.leaked(lambda test, train: test[0].update(id=train[0]["id"], prompt=train[0]["prompt"]))
        self.assertTrue({"E_LEAK_ID", "E_LEAK_EXACT"} <= found)

    def test_normalized_text_leak_with_changed_digits_and_case(self):
        found = self.leaked(lambda test, train: test[0].update(prompt=train[0]["prompt"].upper().replace("800", "850")))
        self.assertIn("E_LEAK_NORMALIZED", found)
        self.assertNotIn("E_LEAK_EXACT", found)

    def test_exact_overlap_does_not_hide_other_normalized_overlap(self):
        train, test = self.rows("train"), self.rows("test")
        train[0]["prompt"] = test[0]["prompt"] = "exact sample apple"
        train[1]["prompt"] = "distinct formula 123"
        test[1]["prompt"] = "DISTINCT FORMULA 456"
        self.write_rows("train", train)
        self.write_rows("test", test)
        report = self.seal()
        self.assertIn("E_LEAK_EXACT", codes(report))
        self.assertIn("E_LEAK_NORMALIZED", codes(report))

    def test_group_leak(self):
        self.assertIn("E_LEAK_GROUP", self.leaked(lambda test, train: test[0].update(group=train[0]["group"])))

    def test_near_duplicate_leak(self):
        text = self.rows("train")[0]["prompt"] + " agora"
        found = self.leaked(lambda test, train: test[0].update(prompt=text))
        self.assertIn("E_LEAK_NEAR", found)

    def test_duplicate_inside_split(self):
        def dup(test, train):
            train[1]["id"] = train[0]["id"]
            train[2]["prompt"] = train[3]["prompt"]
        self.assertTrue({"E_DUP_ID", "E_DUP_EXACT"} <= self.leaked(dup))

    def test_missing_group_value_fails_when_split_by_group(self):
        found = self.leaked(lambda test, train: test[0].pop("group"))
        self.assertIn("E_FIELD_MISSING", found)

    def test_normalize_text_and_shingles(self):
        self.assertEqual(audit.normalize_text("  Largura  de 800 MM\n"), "largura de # mm")
        self.assertEqual(audit.jaccard({"a"}, {"a"}), 1.0)

    def test_near_search_truncation_is_inconclusive_not_ok(self):
        old = audit.MAX_NEAR_PAIRS
        audit.MAX_NEAR_PAIRS = 0
        self.addCleanup(setattr, audit, "MAX_NEAR_PAIRS", old)
        rows = self.rows("test")
        rows[0]["prompt"] = self.rows("train")[0]["prompt"] + " agora"
        self.write_rows("test", rows)
        report = self.seal()
        self.assertIn("E_NEAR_INCOMPLETE", codes(report))
        self.assertFalse(report["near_duplicate_search"]["complete"])


class LicenseAndManifestTests(Workdir):
    def bad(self, mutate):
        t = self.base_doc()
        mutate(t)
        return codes(self.audit_raw(t))

    def test_external_source_without_verified_license_is_blocked(self):
        def m(t):
            t["provenance"]["kind"] = "external"
            t["license"] = {"status": "unknown", "justification": "não verificada"}
        self.assertIn("E_LICENSE_BLOCKED", self.bad(m))

    def test_external_verified_requires_spdx_and_terms(self):
        def m(t):
            t["provenance"]["kind"] = "external"
            t["license"] = {"status": "verified", "justification": "li os termos"}
        self.assertIn("E_LICENSE_BLOCKED", self.bad(m))
        def ok(t):
            t["provenance"]["kind"] = "external"
            t["license"] = {"status": "verified", "spdx": "CC-BY-4.0", "terms_url": "https://example.org/terms", "justification": "termos lidos"}
        self.assertNotIn("E_LICENSE_BLOCKED", self.bad(ok))

    def test_synthetic_cannot_claim_verified_or_unknown_license(self):
        self.assertIn("E_LICENSE_BLOCKED", self.bad(lambda t: t["license"].update(status="unknown")))

    def test_missing_provenance_field_is_schema_error(self):
        self.assertIn("E_SCHEMA", self.bad(lambda t: t["provenance"].pop("origin_revision")))

    def test_holdout_training_flag_must_be_false(self):
        self.assertIn("E_SCHEMA", self.bad(lambda t: t["authorization"].update(training_on_holdout=True)))

    def test_unverified_origin_is_a_warning_not_a_pass_of_provenance(self):
        t = self.base_doc()
        t["provenance"]["origin_verified"] = False
        report = self.audit_raw(t)
        self.assertEqual(report["status"], "OK")
        self.assertEqual(report["warnings"][0]["code"], "W_ORIGIN_UNVERIFIED")

    def test_record_split_requires_group_note(self):
        def m(t):
            t["split_unit"] = "record"
            t.pop("group_key")
        self.assertIn("E_GROUP_MISSING", self.bad(m))

    def test_unsafe_paths_rejected(self):
        for value in ("../x.jsonl", "/etc/passwd", "a//b.jsonl", "a\\b.jsonl", "nul.jsonl", "./x.jsonl",
                      "C:/outside.jsonl", "C:outside.jsonl", "file.jsonl:stream", "."):
            self.assertFalse(contract.safe_relative_path(value), value)
            self.assertIn("E_PATH", self.bad(lambda t, v=value: t["splits"][0].update(path=v)))
        self.assertTrue(contract.safe_relative_path("sub/dir/train.jsonl"))

    def test_duplicate_keys_in_manifest_rejected(self):
        (self.dir / "manifest.json").write_text('{"schema_version": "a", "schema_version": "b"}', encoding="utf-8")
        report = self.audit_dir()
        self.assertEqual(codes(report), {"E_INVALID_JSON"})

    def test_coverage_minimum(self):
        self.assertIn("E_COVERAGE", self.bad(lambda t: t["coverage"]["min_per_class"].update(reject=5)))

    def test_split_roles_and_names(self):
        self.assertIn("E_SPLITS", self.bad(lambda t: t["splits"][1].update(name="train")))
        self.assertIn("E_SPLITS", self.bad(lambda t: t["splits"][2].update(role="validation")))


class ReviewR2Tests(Workdir):
    """Regressões da revisão REV05-R2 (probes B1, A1-A4, M1-M5)."""

    def bad(self, mutate):
        t = self.base_doc()
        mutate(t)
        return codes(self.audit_raw(t))

    def test_b1_same_sha256_or_case_alias_across_splits_is_rejected(self):
        def same_hash(t):
            t["splits"][2]["sha256"] = t["splits"][0]["sha256"]
        self.assertIn("E_SPLITS", self.bad(same_hash))
        def alias(t):
            t["splits"][2]["path"] = t["splits"][0]["path"].upper()
        self.assertIn("E_SPLITS", self.bad(alias))
        with self.assertRaises(access.DataContractError):
            self.write_manifest({**self.base_doc(), "splits": [dict(s, sha256=self.base_doc()["splits"][0]["sha256"]) for s in self.base_doc()["splits"]]})
            access.open_split(self.dir / "manifest.json", "test", purpose="evaluate", base_dir=self.dir)

    def test_a1_blank_license_fields_are_rejected(self):
        def m(t):
            t["provenance"]["kind"] = "external"
            t["license"] = {"status": "verified", "spdx": "  ", "terms_url": "\t", "justification": " "}
        self.assertTrue({"E_SCHEMA", "E_LICENSE_BLOCKED"} & self.bad(m))
        self.assertIn("E_SCHEMA", self.bad(lambda t: t["authorization"].update(source="   ")))

    def test_a2_lone_surrogate_is_a_problem_not_a_crash(self):
        records, problems = hashing.parse_jsonl(b'{"id": "\\ud800"}\n')
        self.assertEqual((records, problems[0][0]), ([], "E_INVALID_JSON"))
        records, problems = hashing.parse_jsonl(b'{"id": "\\ud83d\\ude00"}\n')  # par válido é permitido
        self.assertEqual((len(records), problems), (1, []))
        p = self.dir / "val.jsonl"
        p.write_bytes(p.read_bytes().replace(b"Estante", b"\\ud800Estante", 1))
        report = self.audit_dir()  # hash muda e há surrogate: o relatório só não pode quebrar
        self.assertEqual(report["status"], "FAIL")
        json.dumps(report, ensure_ascii=True)

    def test_a3_nested_keypath_normalizes(self):
        rows = [{"m": {"w": 1.0}}, {"m": {"w": 3.0}}]
        stats = normalize.fit_train_stats(rows, ["m.w"], role="train", source_sha256="0" * 64)
        self.assertEqual(stats["fields"]["m.w"]["mean"], 2.0)
        out = normalize.apply_stats({"m": {"w": 5.0, "k": 1}}, stats)
        self.assertEqual(out, {"m": {"w": 3.0, "k": 1}})
        self.assertEqual(rows[0], {"m": {"w": 1.0}})  # entrada intacta

    def test_a4_fill_manifest_confined_and_requires_class_key(self):
        t = copy.deepcopy(self.template)
        t["splits"][0]["path"] = "../escape.jsonl"
        with self.assertRaises(ValueError):
            build.fill_manifest(t, self.dir)
        rows = self.rows("val")
        rows[0]["label"] = {}
        self.write_rows("val", rows)
        with self.assertRaises(ValueError):
            build.fill_manifest(self.template, self.dir)
        with self.assertRaises(ValueError):
            build.fill_manifest([], self.dir)

    def test_m1_tampered_lf_normalized_hash_on_lf_split_is_caught(self):
        t = self.base_doc()
        t["splits"][0]["sha256_lf_normalized"] = "0" * 64
        self.assertIn("E_HASH_MISMATCH", codes(self.audit_raw(t)))

    def test_m2_reserved_console_names_rejected(self):
        bad = ("CONIN$.jsonl", "conout$.jsonl", "a/CONIN$", "CON .jsonl", "CON.jsonl", "COM0.jsonl", "com\u00b9.jsonl", "foo~1.jsonl",
               "a\x7f.jsonl", " ", "   /x.jsonl", "a.jsonl.", "a /x.jsonl", "a\u00a0b.jsonl", "a\u200bb.jsonl", "x" * 5000)
        for name in bad:
            self.assertFalse(contract.safe_relative_path(name), repr(name))
            with self.assertRaises(access.DataContractError, msg=repr(name)):
                access._validate_relative_path(name)
        for name in ("sub/dir/train.jsonl", "ok name/x.jsonl", "tests/data/fixtures/synthetic_v1/train.jsonl"):
            self.assertTrue(contract.safe_relative_path(name), name)
            access._validate_relative_path(name)
        self.assertEqual(access._validate_relative_path("a/b.jsonl"), ("a", "b.jsonl"))
        t = self.base_doc()  # os três validadores concordam com o RunManifest
        t["splits"][0]["path"] = "CON .jsonl"
        self.assertIn("E_PATH", codes(self.audit_raw(t)))

    def test_m2_unicode_case_alias_of_split_path_rejected(self):
        t = self.base_doc()
        t["splits"][2]["path"] = "\uff34rain.jsonl"  # NFKC/casefold: Ｔrain.jsonl == train.jsonl
        self.assertIn("E_SPLITS", codes(self.audit_raw(t)))

    def test_m3_non_finite_in_extensions_rejected(self):
        t = self.base_doc()
        t["x-note"] = float("nan")
        self.assertIn("E_SCHEMA", codes(contract_errors(t)))
        with self.assertRaises(ValueError):
            build.dumps_manifest(t)

    def test_m4_open_split_checks_bytes_and_purpose_roles(self):
        manifest = self.dir / "manifest.json"
        kw = {"base_dir": self.dir}
        with self.assertRaises(access.DataContractError):
            access.open_split(manifest, "train", purpose="validate", **kw)
        with self.assertRaises(access.DataContractError):
            access.open_split(manifest, "train", purpose="evaluate", **kw)
        self.assertEqual(len(access.open_split(manifest, "val", purpose="validate", **kw)), 4)
        doc = self.base_doc()
        doc["splits"][0]["bytes"] += 1
        self.write_manifest(doc)
        with self.assertRaises(access.DataContractError):
            access.open_split(manifest, "train", purpose="train", **kw)

    def test_m5_cli_non_object_template_fails_cleanly(self):
        (self.dir / "t.json").write_text("[1, 2]", encoding="utf-8")
        out = io.StringIO()
        code = cli.main(["fill-manifest", str(self.dir / "t.json"), "--out", str(self.dir / "o.json"), "--base-dir", str(self.dir)], out=out)
        self.assertEqual(code, cli.EXIT_FAIL)
        self.assertTrue(out.getvalue().startswith("FAIL"))


class ReviewR2FollowUpTests(Workdir):
    """L1-L3 da revisão REV05-R2: reconciliação de contagens, stats estritos e cobertura negativa."""

    def bad(self, mutate):
        t = self.base_doc()
        mutate(t)
        return codes(self.audit_raw(t))

    def retarget(self, doc, name):
        """Reaponta sha256/bytes do split `name` aos bytes atuais, sem parsear (para dados propositalmente ruins)."""
        data = (self.dir / (name + ".jsonl")).read_bytes()
        for sp in doc["splits"]:
            if sp["name"] == name:
                sp.update(sha256=hashing.sha256_bytes(data), bytes=len(data))
                sp.pop("sha256_lf_normalized", None)
        doc.pop("normalization", None)
        return doc

    def test_l1_excluded_count_must_match_reasons(self):
        self.assertIn("E_COUNT_MISMATCH", self.bad(lambda t: t.update(excluded={"count": 100, "reasons": {}})))
        self.assertIn("E_COUNT_MISMATCH", self.bad(lambda t: t.update(excluded={"count": 0, "reasons": {"pii": 5}})))
        self.assertNotIn("E_COUNT_MISMATCH", self.bad(lambda t: t.update(excluded={"count": 5, "reasons": {"pii": 2, "dup": 3}})))

    def test_l2a_stats_must_declare_train_and_valid_inputs(self):
        stats = normalize.fit_train_stats([{"x": 1}, {"x": 3}], ["x"], role="train", source_sha256="a" * 64)
        for key in ("fitted_on", "stats_version"):
            broken = {k: v for k, v in stats.items() if k != key}
            with self.assertRaises(normalize.NormalizationError, msg=key):
                normalize.apply_stats({"x": 1}, broken)
        with self.assertRaises(normalize.NormalizationError):
            normalize.apply_stats({"x": 1}, dict(stats, fitted_on="val"))
        with self.assertRaises(normalize.NormalizationError):
            normalize.fit_train_stats([{"x": 1}], [], role="train", source_sha256="a" * 64)
        for bad in ("", "xyz", "A" * 64, "a" * 63):
            with self.assertRaises(normalize.NormalizationError, msg=bad):
                normalize.fit_train_stats([{"x": 1}], ["x"], role="train", source_sha256=bad)

    def test_l2b_license_error_is_not_duplicated(self):
        t = self.base_doc()
        t["license"]["status"] = "unknown"
        errs = [e for e in contract.validate_manifest(t) if e["code"] == "E_LICENSE_BLOCKED"]
        self.assertEqual(len(errs), 1)

    def test_l2c_empty_split_is_rejected(self):
        (self.dir / "val.jsonl").write_bytes(b"")
        doc = self.retarget(self.base_doc(), "val")
        doc["splits"][1].update(records=0, classes={})
        self.assertIn("E_EMPTY_SPLIT", codes(self.audit_raw(doc)))

    def test_l3_non_finite_numbers_in_manifest_and_audit(self):
        text = (self.dir / "manifest.json").read_text(encoding="utf-8")
        for bad in ("1e999", "NaN", "Infinity", "-Infinity"):
            (self.dir / "manifest.json").write_text(text.rstrip()[:-1] + ', "x-n": %s}' % bad, encoding="utf-8")
            _, load_errors = contract.load_manifest(self.dir / "manifest.json")
            self.assertEqual(load_errors[0]["code"], "E_INVALID_JSON", bad)
            self.assertEqual(codes(self.audit_dir()), {"E_INVALID_JSON"}, bad)

    def test_l3_invalid_sha256_format_is_schema_error(self):
        for bad in ("", "ABC", "G" * 64, "a" * 63, "A" * 64):
            self.assertIn("E_SCHEMA", self.bad(lambda t, b=bad: t["splits"][0].update(sha256=b)), bad)

    def test_l3_invalid_utf8_and_missing_final_newline(self):
        p = self.dir / "val.jsonl"
        good = p.read_bytes()
        p.write_bytes(b'{"id": "\xff"}\n')
        self.assertIn("E_ENCODING", codes(self.audit_raw(self.retarget(self.base_doc(), "val"))))
        p.write_bytes(good.rstrip(b"\n"))
        self.assertIn("E_FINAL_NEWLINE", codes(self.audit_raw(self.retarget(self.base_doc(), "val"))))

    def four_split_doc(self):
        rows = [dict(r, id="fx_%06d" % (300000 + i), group="g9%d" % i, prompt="Teste de carga %d com fatores distintos para o painel %s" % (i, "abcd"[i]))
                for i, r in enumerate(self.rows("test"))]
        self.write_rows("stress", rows)
        t = copy.deepcopy(self.template)
        t["splits"].append({"name": "stress", "role": "holdout", "path": "stress.jsonl"})
        return build.fill_manifest(t, self.dir)

    def test_l3_fourth_split_holdout_role_in_audit_and_access(self):
        doc = self.four_split_doc()
        doc.pop("normalization")
        report = self.audit_raw(doc)
        self.assertEqual(report["status"], "OK", report["errors"])
        manifest = self.dir / "manifest.json"
        kw = {"base_dir": self.dir}
        self.assertEqual(len(access.open_split(manifest, "stress", purpose="evaluate", **kw)), 4)
        for purpose in ("train", "validate"):
            with self.assertRaises(access.HoldoutAccessError):
                access.open_split(manifest, "stress", purpose=purpose, **kw)

    def test_stress_role_is_guarded_like_holdout_and_maps_to_holdout_in_run_manifest(self):
        doc = self.four_split_doc()
        doc.pop("normalization")
        doc["splits"][3]["role"] = "stress"
        report = self.audit_raw(doc)
        self.assertEqual(report["status"], "OK", report["errors"])
        manifest, kw = self.dir / "manifest.json", {"base_dir": self.dir}
        self.assertEqual(len(access.open_split(manifest, "stress", purpose="evaluate", **kw)), 4)
        for purpose in ("train", "validate"):
            with self.assertRaises(access.HoldoutAccessError):
                access.open_split(manifest, "stress", purpose=purpose, **kw)
        block = contract.to_run_manifest_dataset(manifest)
        self.assertEqual([f["role"] for f in block["files"]], ["train", "validation", "test", "holdout"])

    def test_path_base_is_documented_consistently(self):
        schema = (ROOT / "harness" / "data" / "dataset_manifest.v1.schema.json").read_text(encoding="utf-8")
        readme = (ROOT / "harness" / "data" / "README.md").read_text(encoding="utf-8")
        self.assertNotIn("diretório do manifesto", schema + readme)
        self.assertIn("raiz do repositório", schema)
        self.assertIn("raiz do repositório", readme)

    def test_l3_leakage_between_each_split_pair(self):
        doc = self.four_split_doc()
        doc.pop("normalization")
        pairs = {"train|val": ("train", "val"), "val|test": ("val", "test"), "train|stress": ("train", "stress")}
        for label, (a, b) in pairs.items():
            fresh = copy.deepcopy(self.template)
            fresh.pop("normalization")
            fresh["splits"].append({"name": "stress", "role": "holdout", "path": "stress.jsonl"})
            ra, rb = self.rows(a), self.rows(b)
            rb[0]["prompt"] = ra[0]["prompt"]
            rb[0]["id"] = ra[0]["id"]
            self.write_rows(b, rb)
            report = self.audit_raw(build.fill_manifest(fresh, self.dir))
            self.assertTrue({"E_LEAK_ID", "E_LEAK_EXACT"} <= codes(report), label)
            self.assertTrue(any(e["where"] == label for e in report["errors"]), (label, report["errors"]))
            for name in ("train", "val", "test", "stress"):  # restaura
                shutil.copy(FIX / (name + ".jsonl"), self.dir / (name + ".jsonl")) if name != "stress" else self.four_split_doc()

    @unittest.skipUnless(hasattr(__import__("os"), "symlink"), "sem suporte a symlink")
    def test_l3_symlinked_split_is_rejected(self):
        import os
        target = self.dir / "real_train.jsonl"
        (self.dir / "train.jsonl").rename(target)
        try:
            os.symlink(target, self.dir / "train.jsonl")
        except (OSError, NotImplementedError):
            self.skipTest("symlink não permitido neste ambiente")
        report = self.audit_dir()
        self.assertEqual(report["status"], "FAIL")
        self.assertTrue(codes(report) & {"E_PATH", "E_MISSING_FILE"}, report["errors"])
        with self.assertRaises(access.DataContractError):
            access.open_split(self.dir / "manifest.json", "train", purpose="train", base_dir=self.dir)

    def test_l3_external_with_restricted_or_synthetic_status(self):
        for status in ("restricted", "not_applicable_synthetic", "unknown"):
            def m(t, st=status):
                t["provenance"]["kind"] = "external"
                t["license"] = {"status": st, "justification": "x"}
            self.assertIn("E_LICENSE_BLOCKED", self.bad(m), status)


class ReviewR3Tests(Workdir):
    """Regressões da revisão independente R3 (T1-T10)."""

    def bad(self, mutate):
        t = self.base_doc()
        mutate(t)
        return codes(self.audit_raw(t))

    def test_t1_open_split_requires_passing_audit_even_when_raw_hashes_differ(self):
        # holdout copiado para o treino só com LF->CRLF: hashes brutos distintos, mas o conteúdo vaza
        test_rows = self.rows("test")
        self.write_rows("train", self.rows("train") + test_rows, eol="\r\n")
        t = copy.deepcopy(self.template)
        t.pop("normalization")
        t["serialization"]["line_ending"] = "lf"
        doc = build.fill_manifest(t, self.dir)
        self.write_manifest(doc)
        self.assertNotEqual(doc["splits"][0]["sha256"], doc["splits"][2]["sha256"])
        report = self.audit_dir()
        self.assertIn("E_LEAK_ID", codes(report))
        for purpose, name in (("train", "train"), ("evaluate", "test"), ("validate", "val")):
            with self.assertRaises(access.DataContractError, msg=purpose):
                access.open_split(self.dir / "manifest.json", name, purpose=purpose, base_dir=self.dir)
        # JSON com espaços extras: mesmo vazamento, também bloqueado
        self.write_rows("train", self.rows("train")[:12])
        spaced = "".join(json.dumps(r, ensure_ascii=False, separators=(", ", ":  ")) + "\n" for r in test_rows)
        (self.dir / "train.jsonl").write_bytes((self.dir / "train.jsonl").read_bytes() + spaced.encode("utf-8"))
        self.write_manifest(build.fill_manifest(t, self.dir))
        with self.assertRaises(access.DataContractError):
            access.open_split(self.dir / "manifest.json", "train", purpose="train", base_dir=self.dir)

    def test_t2_invisible_only_text_is_blank(self):
        def m(t):
            t["provenance"]["kind"] = "external"
            t["license"] = {"status": "verified", "spdx": "\u200b", "terms_url": "\u200b", "justification": "\u200b"}
        self.assertIn("E_SCHEMA", self.bad(m))

    def test_t3_dotted_path_ambiguity_is_rejected(self):
        ambiguous = [{"m.w": 100, "m": {"w": 1.0}}, {"m.w": 100, "m": {"w": 3.0}}]
        with self.assertRaises(normalize.NormalizationError):
            normalize.fit_train_stats(ambiguous, ["m.w"], role="train", source_sha256="a" * 64)
        stats = normalize.fit_train_stats([{"m": {"w": 1.0}}, {"m": {"w": 3.0}}], ["m.w"], role="train", source_sha256="a" * 64)
        with self.assertRaises(normalize.NormalizationError):
            normalize.apply_stats(ambiguous[0], stats)

    def test_t4_every_accepted_path_is_accepted_by_run_manifest_rules(self):
        from harness.schemas import validate as run_validate
        for name in ("CON .jsonl", "foo~1.jsonl", "a\x7f.jsonl", "a\u00a0b.jsonl", "COM\u00b9.jsonl"):
            self.assertFalse(contract.safe_relative_path(name), repr(name))
        t = self.base_doc()
        for sp in t["splits"]:
            self.assertTrue(contract.safe_relative_path(sp["path"]))
        run = json.loads((ROOT / "harness" / "tests" / "fixtures" / "valid" / "run_manifest_planned.json").read_text(encoding="utf-8"))
        run["dataset"] = contract.to_run_manifest_dataset(FIX / "manifest.json")
        errs = [e for e in run_validate.validate_document(run)["errors"] if e["path"].startswith("/dataset")]
        self.assertEqual(errs, [])

    def test_t5_t6_fill_manifest_rejects_symlinked_components(self):
        import os
        real = self.dir / "sub"
        real.mkdir()
        (real / "x.jsonl").write_bytes((self.dir / "train.jsonl").read_bytes())
        link = self.dir / "link"
        try:
            os.symlink(real, link, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("symlink não permitido neste ambiente")
        t = copy.deepcopy(self.template)
        t["splits"][0]["path"] = "link/x.jsonl"
        with self.assertRaises(ValueError):
            build.fill_manifest(t, self.dir)

    def test_t7_class_must_be_text(self):
        for bad in (1, True, None, "", "  "):
            rows = self.rows("val")
            rows[0]["label"] = {"action": bad}
            self.write_rows("val", rows)
            with self.assertRaises(ValueError, msg=repr(bad)):
                build.fill_manifest(self.template, self.dir)

    def test_t8_in_memory_surrogate_and_decimal_extensions(self):
        from decimal import Decimal
        for value in ("\ud800", Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity"), float("nan")):
            t = self.base_doc()
            t["x-ext"] = value
            self.assertIn("E_SCHEMA", {e["code"] for e in contract.validate_manifest(t)}, repr(value))
        t = self.base_doc()
        t["x-ext"] = {"\ud800": 1}
        self.assertIn("E_SCHEMA", {e["code"] for e in contract.validate_manifest(t)})

    def test_t9_trailing_newline_in_sha256_is_invalid(self):
        for bad in ("a" * 64 + "\n", "a" * 64 + " "):
            with self.assertRaises(normalize.NormalizationError, msg=repr(bad)):
                normalize.fit_train_stats([{"x": 1}], ["x"], role="train", source_sha256=bad)
        self.assertIn("E_SCHEMA", self.bad(lambda t: t["splits"][0].update(sha256="a" * 64 + "\n")))

    def test_t10_cli_output_to_directory_fails_cleanly(self):
        out = io.StringIO()
        target = self.dir / "outdir"
        target.mkdir()
        code = cli.main(["fill-manifest", str(FIX / "manifest.template.json"), "--out", str(target)], out=out)
        self.assertEqual(code, cli.EXIT_FAIL)
        self.assertTrue(out.getvalue().startswith("FAIL"))


def contract_errors(doc):
    return {"errors": contract.validate_manifest(doc)}


class NormalizationTests(Workdir):
    def test_fit_only_on_train(self):
        rows = self.rows("train")
        with self.assertRaises(normalize.NormalizationError):
            normalize.fit_train_stats(rows, ["width_mm"], role="validation", source_sha256="0" * 64)
        with self.assertRaises(normalize.NormalizationError):
            normalize.fit_train_stats(rows, ["prompt"], role="train", source_sha256="0" * 64)

    def test_stats_values_and_apply(self):
        stats = normalize.fit_train_stats([{"x": 1}, {"x": 3}], ["x"], role="train", source_sha256="0" * 64)
        self.assertEqual((stats["fields"]["x"]["mean"], stats["fields"]["x"]["std"]), (2.0, 1.0))
        self.assertEqual(normalize.apply_stats({"x": 5}, stats)["x"], 3.0)
        flat = normalize.fit_train_stats([{"x": 2}, {"x": 2}], ["x"], role="train", source_sha256="0" * 64)
        self.assertEqual(normalize.apply_stats({"x": 9}, flat)["x"], 0.0)

    def test_manifest_cannot_fit_on_non_train_split(self):
        t = self.base_doc()
        t["normalization"]["fit_split"] = "val"
        self.assertIn("E_NORMALIZATION", codes(self.audit_raw(t)))

    def test_stats_from_other_data_are_rejected(self):
        stats = normalize.fit_train_stats(self.rows("val"), ["width_mm"], role="train", source_sha256=hashing.sha256_file(self.dir / "val.jsonl"))
        raw = normalize.dumps_stats(stats)
        (self.dir / "train_stats.json").write_bytes(raw)
        t = self.base_doc()
        t["normalization"]["stats_sha256"] = hashing.sha256_bytes(raw)
        self.assertIn("E_NORMALIZATION", codes(self.audit_raw(t)))

    def test_resealed_forged_stats_fail_recomputation(self):
        original = self.base_doc()
        for field, value in (("mean", 999999999), ("std", 0), ("min", -1), ("max", 999999999)):
            with self.subTest(field=field):
                t = copy.deepcopy(original)
                p = self.dir / "train_stats.json"
                stats = json.loads(p.read_bytes())
                stats["fields"]["width_mm"][field] = value
                raw = json.dumps(stats).encode("utf-8")
                p.write_bytes(raw)
                t["normalization"]["stats_sha256"] = hashing.sha256_bytes(raw)
                report = self.audit_raw(t)
                self.assertIn("E_NORMALIZATION", codes(report))
                self.assertNotIn("E_HASH_MISMATCH", codes(report))
                # Restore the pristine synthetic fixture for the next mutation.
                shutil.copy(FIX / "train_stats.json", p)
                self.write_manifest(original)

    def test_tampered_stats_fail_hash(self):
        p = self.dir / "train_stats.json"
        p.write_bytes(p.read_bytes().replace(b'"n": 12', b'"n": 13'))
        self.assertIn("E_HASH_MISMATCH", codes(self.audit_dir()))


class AccessAndBridgeTests(Workdir):
    def test_open_split_verifies_and_guards_holdout(self):
        manifest = FIX / "manifest.json"
        self.assertEqual(len(access.open_split(manifest, "train", purpose="train")), 12)
        self.assertEqual(len(access.open_split(manifest, "test", purpose="evaluate")), 4)
        manifest = self.dir / "manifest.json"
        kw = {"base_dir": self.dir}
        with self.assertRaises(access.HoldoutAccessError):
            access.open_split(manifest, "test", purpose="train", **kw)
        with self.assertRaises(access.HoldoutAccessError):
            access.open_split(manifest, "test", purpose="validate", **kw)
        with self.assertRaises(access.DataContractError):
            access.open_split(manifest, "val", purpose="train", **kw)
        with self.assertRaises(access.DataContractError):
            access.open_split(manifest, "nope", purpose="evaluate", **kw)
        with self.assertRaises(access.DataContractError):
            access.open_split(manifest, "train", purpose="whatever", **kw)

    def test_open_split_fails_closed_on_hash_mismatch(self):
        p = self.dir / "train.jsonl"
        p.write_bytes(p.read_bytes().replace(b"Calcule", b"Calcula"))
        with self.assertRaises(access.DataContractError):
            access.open_split(self.dir / "manifest.json", "train", purpose="train", base_dir=self.dir)

    def test_dataset_block_is_accepted_by_run_manifest_validator(self):
        run = json.loads((ROOT / "harness" / "tests" / "fixtures" / "valid" / "run_manifest_planned.json").read_text(encoding="utf-8"))
        run["dataset"] = contract.to_run_manifest_dataset(FIX / "manifest.json")
        self.assertFalse(run["dataset"]["holdout_used_for_training"])
        result = run_validate.validate_document(run)
        self.assertNotIn("/dataset", [e["path"][:8] for e in result["errors"]], result["errors"])
        self.assertEqual({f["role"] for f in run["dataset"]["files"]}, {"train", "validation", "test"})
        self.assertEqual(run["dataset"]["files"][0]["path"], "tests/data/fixtures/synthetic_v1/train.jsonl")


class CliTests(Workdir):
    def run_cli(self, *argv):
        out = io.StringIO()
        return cli.main(list(argv), out=out), out.getvalue()

    def test_audit_exit_codes_and_json(self):
        code, text = self.run_cli("audit", str(FIX / "manifest.json"))
        self.assertEqual((code, text.split()[0]), (cli.EXIT_OK, "OK"))
        p = self.dir / "test.jsonl"
        p.write_bytes(p.read_bytes().replace(b"Cabideiro", b"Cabideira"))
        code, text = self.run_cli("audit", "--format", "json", "--base-dir", str(self.dir), str(self.dir / "manifest.json"))
        self.assertEqual(code, cli.EXIT_FAIL)
        self.assertEqual(json.loads(text)["status"], "FAIL")

    def test_fill_manifest_and_run_dataset(self):
        out = self.dir / "filled.json"
        code, _ = self.run_cli("fill-manifest", str(FIX / "manifest.template.json"), "--out", str(out))
        self.assertEqual(code, cli.EXIT_OK)
        self.assertEqual(out.read_bytes(), (FIX / "manifest.json").read_bytes())
        code, text = self.run_cli("run-dataset", str(FIX / "manifest.json"))
        self.assertEqual(code, cli.EXIT_OK)
        self.assertEqual(json.loads(text)["files"][0]["path"], "tests/data/fixtures/synthetic_v1/train.jsonl")
        code, _ = self.run_cli("run-dataset", str(self.dir / "nao-existe.json"))
        self.assertEqual(code, cli.EXIT_FAIL)


if __name__ == "__main__":
    unittest.main()
