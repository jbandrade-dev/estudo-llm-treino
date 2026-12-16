"""Testes de aceitação da issue #14 (03B): PINN e baseline supervisionado.

Escritos por sessão independente do executor (contrato em
ACCEPTANCE_CONTRACT_03B.md). Caixa-preta: usam ``model.report_check``
(validate_report, replay), o relatório versionado e, como oráculo, apenas a
referência da #13 (Euler-Bernoulli analítico, malhas e métricas) mais
diferenças finitas calculadas aqui. Resultado negativo válido passa: o gate
L2 <= 1% é conferido por coerência, não exigido.

Rodar (raiz do repositório):
  python -m unittest discover -s experiments/03-pinn/model/tests -v
"""
import copy
import importlib
import importlib.util
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

EXP = Path(__file__).resolve().parents[2]  # experiments/03-pinn
if str(EXP) not in sys.path:
    sys.path.insert(0, str(EXP))

import reference as ref  # noqa: E402
from reference.grids import GRID_CONFIG_KEYS  # noqa: E402

REPORT = EXP / "reports" / "03b_pinn_report.json"
VARIANTS = ("pinn_penalty", "pinn_hard_bc", "supervised_mlp")
LOSS_TERMS = {"pinn_penalty": {"residual", "bc"}, "pinn_hard_bc": {"residual"}, "supervised_mlp": {"data"}}
GATE = 0.01


def _real_torch_available():
    spec = importlib.util.find_spec("torch")
    if spec is None or spec.origin is None:
        return False
    import torch
    return hasattr(torch, "nn")


needs_torch = unittest.skipUnless(_real_torch_available(), "torch real não instalado (CI não tem torch)")


def _check():
    return importlib.import_module("model.report_check")


def _strict_load(path):
    def no_const(name):
        raise ValueError(f"constante JSON proibida: {name}")
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=no_const)


def _close(a, b, rel=1e-9, abs_tol=1e-12):
    return math.isclose(a, b, rel_tol=rel, abs_tol=abs_tol)


def _w_ref(xi):
    return [ref.dimensionless_deflection(x) for x in xi]


def _fd4(fn, x, h):
    return (fn(x - 2 * h) - 4 * fn(x - h) + 6 * fn(x) - 4 * fn(x + h) + fn(x + 2 * h)) / h ** 4


def _fd2(fn, x, h):
    return (fn(x - h) - 2 * fn(x) + fn(x + h)) / h ** 2


class _WithReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not REPORT.is_file():
            raise AssertionError("falta experiments/03-pinn/reports/03b_pinn_report.json")
        cls.report = _strict_load(REPORT)
        cls.bundle = ref.load_provisional_fixtures()
        cls.any_spec = cls.bundle.valid_cases[0].spec
        cls.grids = ref.build_separated_grids(cls.any_spec, **cls.report["grid"])

    def runs(self):
        return self.report["runs"]

    def replay(self, run, xi):
        out = _check().replay(run, list(xi))
        self.assertEqual(len(out), 5)
        cols = [[float(v) for v in col] for col in out]
        for col in cols:
            self.assertEqual(len(col), len(xi))
            self.assertTrue(all(math.isfinite(v) for v in col))
        return cols


class OracleSanity(unittest.TestCase):
    """O instrumento destes testes tem de estar certo antes de julgar o modelo."""

    def test_finite_difference_oracle_on_the_analytic_solution(self):
        f = ref.dimensionless_deflection
        for x in (0.1, 0.37, 0.5, 0.9):
            self.assertAlmostEqual(_fd4(f, x, 0.01), 1.0, places=6)
            self.assertAlmostEqual(_fd2(f, x, 0.002), ref.dimensionless_curvature(x), places=6)
        self.assertEqual(f(0.0), 0.0)
        self.assertEqual(f(1.0), 0.0)

    def test_signed_scale_maps_dimensionless_to_physical(self):
        for case in ref.load_provisional_fixtures().valid_cases:
            spec = case.spec
            if spec.distributed_load_n_per_m == 0:
                continue
            oracle = ref.EulerBernoulliOracle(spec)
            w0 = oracle.scales.signed_deflection_scale_m
            x = 0.3 * spec.length_m
            self.assertTrue(_close(oracle.deflection(x), w0 * ref.dimensionless_deflection(x / spec.length_m), rel=1e-9))


class ReportStructure(_WithReport):
    def test_header(self):
        r = self.report
        self.assertEqual(r["schema_version"], "engmath.03b.pinn_report/1")
        self.assertEqual(r["fixture_sha256"], ref.compute_file_sha256())
        self.assertEqual(set(r["grid"]), set(GRID_CONFIG_KEYS))
        ref.validate_grid_config(r["grid"])
        self.assertEqual(r["gate"], {"metric": "rel_l2", "threshold": GATE})

    def test_three_variants_three_seeds(self):
        seeds = {v: set() for v in VARIANTS}
        keys = set()
        for run in self.runs():
            self.assertIn(run["variant"], VARIANTS)
            self.assertIsInstance(run["seed"], int)
            seeds[run["variant"]].add(run["seed"])
            self.assertNotIn((run["variant"], run["seed"]), keys, "run duplicado")
            keys.add((run["variant"], run["seed"]))
        for v in VARIANTS:
            self.assertGreaterEqual(len(seeds[v]), 3, f"{v}: três sementes para conclusão comparativa")
        self.assertEqual(len({frozenset(s) for s in seeds.values()}), 1, "mesmas sementes em todas as variantes")

    def test_run_fields_and_budget(self):
        for run in self.runs():
            with self.subTest(variant=run["variant"], seed=run["seed"]):
                self.assertIsInstance(run["steps"], int)
                self.assertGreater(run["steps"], 0)
                self.assertTrue(0 < run["elapsed_s"] <= 900, "CPU smoke <= 15 min por corrida")
                self.assertIsInstance(run["gate_passed"], bool)
                losses = run["losses"]
                self.assertEqual(set(losses), LOSS_TERMS[run["variant"]], "termos de perda monitorados separadamente")
                for name, value in losses.items():
                    self.assertTrue(math.isfinite(value) and value >= 0, name)
                m = run["metrics"]
                for k in ("rel_l2", "max_abs_error", "residual_rms", "residual_max"):
                    self.assertTrue(math.isfinite(m[k]) and m[k] >= 0, k)
                self.assertEqual(set(m["bc"]), {"w_0", "w_1", "d2_0", "d2_1"})
        total = sum(run["elapsed_s"] for run in self.runs())
        self.assertLessEqual(total, 3600)


class GridsAreSeparated(_WithReport):
    def test_evaluation_grid_is_the_reference_grid(self):
        expected = list(self.grids.evaluation_xi)
        for run in self.runs():
            with self.subTest(variant=run["variant"], seed=run["seed"]):
                self.assertEqual(run["eval"]["xi"], expected)
                self.assertEqual(len(run["eval"]["w_hat_pred"]), len(expected))

    def test_training_points_never_touch_evaluation_points(self):
        eval_xi = list(self.grids.evaluation_xi)
        min_sep = self.report["grid"]["min_separation_xi"]
        for run in self.runs():
            train = run["train_xi"]
            with self.subTest(variant=run["variant"], seed=run["seed"]):
                self.assertGreaterEqual(len(train), 8)
                self.assertTrue(all(0.0 <= x <= 1.0 for x in train))
                gap = min(abs(a - b) for a in train for b in eval_xi)
                self.assertGreaterEqual(gap, min_sep)
                interior = [x for x in train if 0.0 < x < 1.0]
                ref.assert_disjoint_grids(tuple(interior), tuple(eval_xi), min_separation_xi=min_sep)


class MetricsAreReproducible(_WithReport):
    def test_replay_reproduces_stored_predictions(self):
        for run in self.runs():
            w = self.replay(run, run["eval"]["xi"])[0]
            with self.subTest(variant=run["variant"], seed=run["seed"]):
                for a, b in zip(w, run["eval"]["w_hat_pred"]):
                    self.assertTrue(_close(a, b, rel=1e-9, abs_tol=1e-12), (a, b))

    def test_error_metrics_recomputed_against_analytic_oracle(self):
        for run in self.runs():
            xi, pred = run["eval"]["xi"], run["eval"]["w_hat_pred"]
            exact = _w_ref(xi)
            m = run["metrics"]
            with self.subTest(variant=run["variant"], seed=run["seed"]):
                self.assertTrue(_close(m["rel_l2"], ref.relative_l2_error(pred, exact), rel=1e-9, abs_tol=1e-15))
                self.assertTrue(_close(m["max_abs_error"], ref.max_absolute_error(pred, exact), rel=1e-9, abs_tol=1e-15))
                self.assertEqual(run["gate_passed"], m["rel_l2"] <= GATE)

    def test_residual_and_boundary_recomputed_from_replay(self):
        for run in self.runs():
            d4 = self.replay(run, run["eval"]["xi"])[4]
            res = [v - 1.0 for v in d4]
            rms = math.sqrt(sum(r * r for r in res) / len(res))
            w, _, d2, _, _ = self.replay(run, [0.0, 1.0])
            m = run["metrics"]
            with self.subTest(variant=run["variant"], seed=run["seed"]):
                self.assertTrue(_close(m["residual_rms"], rms, rel=1e-6, abs_tol=1e-12))
                self.assertTrue(_close(m["residual_max"], max(abs(r) for r in res), rel=1e-6, abs_tol=1e-12))
                for key, value in (("w_0", w[0]), ("w_1", w[1]), ("d2_0", d2[0]), ("d2_1", d2[1])):
                    self.assertTrue(_close(m["bc"][key], value, rel=1e-6, abs_tol=1e-12), key)

    def test_hard_boundary_variant_satisfies_boundary_exactly(self):
        for run in self.runs():
            if run["variant"] != "pinn_hard_bc":
                continue
            for key, value in run["metrics"]["bc"].items():
                self.assertLess(abs(value), 1e-9, f"imposição forte: {key}")

    def test_derivatives_agree_with_independent_finite_differences(self):
        """d2 e d4 do replay são derivadas de w em unidades de ŵ, não outra grandeza."""
        probe = [0.1, 0.25, 0.4, 0.5, 0.63, 0.8, 0.9]
        for run in self.runs():
            cache = {}

            def w_at(x, _run=run, _cache=cache):
                if x not in _cache:
                    _cache[x] = self.replay(_run, [x])[0][0]
                return _cache[x]

            _, _, d2, _, d4 = self.replay(run, probe)
            wild = 1.0 + max(abs(v - 1.0) for v in d4)
            with self.subTest(variant=run["variant"], seed=run["seed"]):
                for x, a2, a4 in zip(probe, d2, d4):
                    self.assertLess(abs(_fd2(w_at, x, 0.002) - a2), 1e-3 * wild, f"d2 em {x}")
                    self.assertLess(abs(_fd4(w_at, x, 0.004) - a4), 5e-2 * wild, f"d4 em {x}")
                left = ref.finite_difference_second_derivative_left(w_at, 0.0, 1e-3)
                right = ref.finite_difference_second_derivative_right(w_at, 1.0, 1e-3)
                self.assertLess(abs(left - run["metrics"]["bc"]["d2_0"]), 1e-2 * wild)
                self.assertLess(abs(right - run["metrics"]["bc"]["d2_1"]), 1e-2 * wild)

    def test_dimensional_cases_recomputed_with_si_oracle(self):
        runs = {(r["variant"], r["seed"]): r for r in self.runs()}
        seen = set()
        for entry in self.report["cases"]:
            seen.add((entry["case_id"], entry["variant"], entry["seed"]))
        for case in self.bundle.valid_cases:
            spec = case.spec
            for key in runs:
                self.assertIn((spec.case_id, *key), seen, "todo caso válido para toda corrida")
        by_case = {c.spec.case_id: c.spec for c in self.bundle.valid_cases}
        evaluated = 0
        for entry in self.report["cases"]:
            spec = by_case[entry["case_id"]]
            with self.subTest(case=entry["case_id"], variant=entry["variant"], seed=entry["seed"]):
                if spec.distributed_load_n_per_m == 0:
                    self.assertEqual(entry["status"], "NOT_APPLICABLE_ZERO_LOAD")
                    self.assertIsNone(entry["rel_l2_m"])
                    continue
                self.assertEqual(entry["status"], "EVALUATED")
                oracle = ref.EulerBernoulliOracle(spec)
                grids = ref.build_separated_grids(spec, **self.report["grid"])
                w_hat = self.replay(runs[(entry["variant"], entry["seed"])], grids.evaluation_xi)[0]
                pred = [oracle.scales.signed_deflection_scale_m * v for v in w_hat]
                exact = [oracle.deflection(x) for x in grids.evaluation_x_m]
                self.assertTrue(_close(entry["rel_l2_m"], ref.relative_l2_error(pred, exact), rel=1e-6, abs_tol=1e-10))
                evaluated += 1
        self.assertGreater(evaluated, 0)

    def test_report_does_not_hide_a_negative_result(self):
        """Negativo válido é aceito; o que não se aceita é gate incoerente com os números."""
        for run in self.runs():
            exact = _w_ref(run["eval"]["xi"])
            recomputed = ref.relative_l2_error(self.replay(run, run["eval"]["xi"])[0], exact)
            self.assertEqual(run["gate_passed"], recomputed <= GATE, (run["variant"], run["seed"]))


class ValidatorCatchesTampering(_WithReport):
    def _problems(self, doc, allow_nan=False):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "03b_pinn_report.json"
            path.write_text(json.dumps(doc, allow_nan=allow_nan), encoding="utf-8")
            out = _check().validate_report(path)
        self.assertIsInstance(out, list)
        return out

    def test_committed_report_is_clean_even_from_another_directory(self):
        self.assertEqual(_check().validate_report(REPORT), [])
        self.assertEqual(self._problems(copy.deepcopy(self.report)), [])

    def _bump_first_float(self, node):
        if isinstance(node, list):
            for i, v in enumerate(node):
                if isinstance(v, float):
                    node[i] = v + 0.25
                    return True
                if self._bump_first_float(v):
                    return True
        elif isinstance(node, dict):
            for k in sorted(node):
                v = node[k]
                if isinstance(v, float):
                    node[k] = v + 0.25
                    return True
                if self._bump_first_float(v):
                    return True
        return False

    def test_each_tampering_is_reported(self):
        colloc = self.grids.collocation_xi[3]

        def t_prediction(d):
            d["runs"][0]["eval"]["w_hat_pred"][10] += 1e-3

        def t_metric(d):
            d["runs"][0]["metrics"]["rel_l2"] *= 0.5

        def t_gate(d):
            d["runs"][0]["gate_passed"] = not d["runs"][0]["gate_passed"]

        def t_fixture(d):
            d["fixture_sha256"] = "0" * 64

        def t_eval_grid(d):
            d["runs"][0]["eval"]["xi"][0] = colloc

        def t_residual(d):
            d["runs"][-1]["metrics"]["residual_rms"] = 0.0
            d["runs"][-1]["metrics"]["residual_max"] = 0.0

        def t_bc(d):
            d["runs"][0]["metrics"]["bc"]["d2_0"] += 0.5

        def t_drop_variant(d):
            d["runs"] = [r for r in d["runs"] if r["variant"] != "supervised_mlp"]

        def t_threshold(d):
            d["gate"]["threshold"] = 0.5

        def t_leak(d):
            d["runs"][0]["train_xi"][0] = d["runs"][0]["eval"]["xi"][5]

        def t_weights(d):
            self.assertTrue(self._bump_first_float(d["runs"][0]["params"]))

        def t_case(d):
            entry = next(c for c in d["cases"] if c["rel_l2_m"] is not None)
            entry["rel_l2_m"] = entry["rel_l2_m"] * 3 + 1e-3

        def t_schema(d):
            d["schema_version"] = "engmath.03b.pinn_report/0"

        for fn in (t_prediction, t_metric, t_gate, t_fixture, t_eval_grid, t_residual, t_bc, t_drop_variant,
                   t_threshold, t_leak, t_weights, t_case, t_schema):
            doc = copy.deepcopy(self.report)
            fn(doc)
            with self.subTest(tamper=fn.__name__):
                self.assertNotEqual(self._problems(doc), [], f"{fn.__name__} passou despercebido")

    def test_non_finite_numbers_are_rejected(self):
        doc = copy.deepcopy(self.report)
        doc["runs"][0]["metrics"]["rel_l2"] = float("nan")
        self.assertNotEqual(self._problems(doc, allow_nan=True), [])
        doc = copy.deepcopy(self.report)
        doc["runs"][0]["eval"]["w_hat_pred"][0] = float("inf")
        self.assertNotEqual(self._problems(doc, allow_nan=True), [])

    def test_malformed_file_does_not_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.json"
            path.write_text("{not json", encoding="utf-8")
            self.assertNotEqual(_check().validate_report(path), [])
            self.assertNotEqual(_check().validate_report(Path(tmp) / "ausente.json"), [])


class ReplayIsTorchFree(unittest.TestCase):
    def test_report_check_does_not_import_torch(self):
        import subprocess
        code = ("import sys; sys.path.insert(0, %r)\nimport model.report_check\n"
                "assert 'torch' not in sys.modules\n" % str(EXP))
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)


@needs_torch
class TorchTraining(unittest.TestCase):
    def _train(self, variant, seed, steps=60):
        return importlib.import_module("model.pinn_torch").train_variant(variant, seed=seed, max_steps=steps)

    def test_short_training_is_deterministic_and_finite(self):
        probe = [0.0, 0.2, 0.5, 0.8, 1.0]
        for variant in VARIANTS:
            a, b, c = self._train(variant, 3407), self._train(variant, 3407), self._train(variant, 3408)
            ra, rb, rc = (_check().replay(r, probe) for r in (a, b, c))
            with self.subTest(variant=variant):
                self.assertEqual([list(map(float, col)) for col in ra], [list(map(float, col)) for col in rb])
                self.assertNotEqual([float(v) for v in ra[0]], [float(v) for v in rc[0]])
                self.assertEqual(set(a["losses"]), LOSS_TERMS[variant])
                self.assertTrue(all(math.isfinite(v) for v in a["losses"].values()))
                self.assertEqual((a["variant"], a["seed"]), (variant, 3407))
                self.assertLessEqual(a["steps"], 60)

    def test_supervised_baseline_trains_only_on_collocation_side(self):
        run = self._train("supervised_mlp", 3407)
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        spec = ref.load_provisional_fixtures().valid_cases[0].spec
        grids = ref.build_separated_grids(spec, **report["grid"])
        gap = min(abs(a - b) for a in run["train_xi"] for b in grids.evaluation_xi)
        self.assertGreaterEqual(gap, report["grid"]["min_separation_xi"])

    def test_training_reduces_the_objective(self):
        short = self._train("pinn_hard_bc", 3407, steps=5)
        longer = self._train("pinn_hard_bc", 3407, steps=200)
        self.assertLess(longer["losses"]["residual"], short["losses"]["residual"])


if __name__ == "__main__":
    unittest.main()
