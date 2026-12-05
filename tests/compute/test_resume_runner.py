"""Resume vs contínuo (#8) com tolerância, mutações detectadas, limites, timeout suave e retry <= 1."""

import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from harness.compute import checkpoint as ck  # noqa: E402
from harness.compute import smoke  # noqa: E402
from harness.compute.runner import Limits, run  # noqa: E402
from harness.compute.synthetic import COMPONENTS, SyntheticTrainer  # noqa: E402

CPU_SMOKE_BUDGET_SECONDS = 900


def big(steps, retries=0, seconds=10 ** 6, tokens=10 ** 9):
    return Limits(max_steps=steps, max_tokens=tokens, max_seconds=seconds, max_retries=retries)


class FakeClock:
    def __init__(self, tick):
        self.t, self.tick = 0.0, tick

    def __call__(self):
        self.t += self.tick
        return self.t


class Flaky(SyntheticTrainer):
    """Falha nos passos absolutos listados, uma vez cada (ou sempre, se persistent)."""

    def __init__(self, fail_at=(), persistent=False, **kw):
        super().__init__(**kw)
        self.fail_at, self.persistent, self.failed = set(fail_at), persistent, set()

    def train_step(self):
        s = self.step_count
        if s in self.fail_at and (self.persistent or s not in self.failed):
            self.failed.add(s)
            self.model["w"] = float("nan")  # estado parcial corrompido
            raise RuntimeError("falha transitória simulada")
        return super().train_step()


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def continuous(self, n=12, seed=0):
        t = SyntheticTrainer(seed=seed, total_steps=n)
        run(t, n, big(n), self.dir / "cont")
        return t.state_dict()


class TestResumeVsContinuous(Base):
    def test_smoke_report_passes_within_cpu_budget(self):
        t0 = time.monotonic()
        rep = smoke.resume_vs_continuous(total_steps=12, resume_at=5, seed=0)
        self.assertLess(time.monotonic() - t0, CPU_SMOKE_BUDGET_SECONDS)
        self.assertEqual(rep["status"], "PASS", rep)
        self.assertEqual(rep["continuous_state_sha256"], rep["resumed_state_sha256"])
        self.assertEqual(rep["undetected_mutations"], [])
        self.assertEqual(set(rep["mutations"]), set(COMPONENTS))

    def test_resume_points_and_seeds(self):
        for seed in (0, 7):
            for k in (1, 8, 9, 11):  # 8/9 cruzam a fronteira de época (32 pontos / batch 4)
                with self.subTest(seed=seed, resume_at=k):
                    rep = smoke.resume_vs_continuous(total_steps=12, resume_at=k, seed=seed, mutations=())
                    self.assertEqual(rep["status"], "PASS", rep["checks"])

    def test_multiple_interruptions_equal_continuous(self):
        expected = self.continuous(20)
        ckdir = self.dir / "multi"
        for stop in (3, 9, 10, 17, 20):
            t = SyntheticTrainer(seed=0, total_steps=20)
            r = run(t, stop, big(20), ckdir)
            self.assertIn(r["run_state"], ("COMPLETED",))
        self.assertEqual(ck.load_latest(ckdir)[0], expected)

    def test_each_mutation_individually_detected(self):
        for comp in COMPONENTS:
            with self.subTest(comp=comp):
                rep = smoke.resume_vs_continuous(mutations=(comp,))
                self.assertTrue(rep["mutations"][comp]["detected"], comp)

    def test_tolerance_semantics(self):
        a = {"x": 1.0, "l": [1, 2], "s": "a"}
        self.assertEqual(smoke.compare_states(a, {"x": 1.0 + 1e-15, "l": [1, 2], "s": "a"}), [])
        self.assertEqual(smoke.compare_states(a, {"x": 1.0 + 1e-9, "l": [1, 2], "s": "a"}), ["/x"])
        self.assertEqual(smoke.compare_states(a, {"x": 1.0 + 1e-9, "l": [1, 2], "s": "a"}, rtol=1e-6), [])
        self.assertEqual(smoke.compare_states(a, {"x": 1.0, "l": [1], "s": "a"}), ["/l[len]"])
        self.assertEqual(smoke.compare_states(a, {"x": 1.0, "l": [1, 2]}), ["/s"])
        self.assertEqual(smoke.compare_states({"v": float("nan")}, {"v": float("nan")}), ["/v"])
        self.assertEqual(smoke.compare_states({"v": True}, {"v": 1}), ["/v"])
        self.assertEqual(smoke.compare_states({"v": None}, {"v": 0}), ["/v"])

    def test_invalid_resume_point(self):
        for k in (0, 12, 13):
            with self.assertRaises(ValueError):
                smoke.resume_vs_continuous(total_steps=12, resume_at=k)


class TestLimits(Base):
    def test_max_steps_stops_before_limit_with_checkpoint(self):
        t = SyntheticTrainer(total_steps=12)
        r = run(t, 12, big(4), self.dir / "c")
        self.assertEqual((r["run_state"], r["step"], r["observed"]["steps"]), ("BLOCKED", 4, 4))
        self.assertIn("max_steps", r["reason"])
        self.assertEqual(ck.load_latest(self.dir / "c")[0]["step"], 4)

    def test_max_tokens_never_exceeded(self):
        t = SyntheticTrainer(total_steps=12, batch_size=4)
        r = run(t, 12, big(12, tokens=10), self.dir / "c")
        self.assertEqual(r["run_state"], "BLOCKED")
        self.assertEqual(r["observed"]["tokens"], 8)
        self.assertLessEqual(r["observed"]["tokens"], 10)

    def test_time_limit_stops_with_margin_before_exceeding(self):
        clock = FakeClock(tick=1.0)  # cada chamada avança 1s: passo ~1s
        t = SyntheticTrainer(total_steps=100)
        r = run(t, 100, big(100, seconds=10), self.dir / "c", clock=clock)
        self.assertEqual(r["run_state"], "BLOCKED")
        self.assertIn("max_seconds", r["reason"])
        self.assertLessEqual(r["observed"]["seconds"], 10 + 1.0)  # a medição final custa um tick
        self.assertEqual(ck.load_latest(self.dir / "c")[0]["step"], r["step"])

    def test_observed_cost_always_zero_and_fits_authorization(self):
        r = run(SyntheticTrainer(total_steps=6), 6, big(6), self.dir / "c")
        self.assertEqual(r["run_state"], "COMPLETED")
        self.assertEqual(r["observed"]["cost"], 0)
        self.assertLessEqual(r["observed"]["steps"], 6)

    def test_periodic_checkpoints_and_resume_event(self):
        r = run(SyntheticTrainer(total_steps=12), 6, big(12), self.dir / "c", checkpoint_every=2, keep_last=2)
        self.assertEqual([e["step"] for e in r["events"] if e["event"] == "checkpoint"], [2, 4, 6])
        r2 = run(SyntheticTrainer(total_steps=12), 12, big(12), self.dir / "c")
        self.assertEqual(r2["resumed_from"], 6)
        self.assertEqual(r2["observed"]["steps"], 6)

    def test_limits_validation(self):
        with self.assertRaises(ValueError):
            Limits(1, 1, 1, max_retries=2)
        with self.assertRaises(ValueError):
            Limits(True, 1, 1)
        with self.assertRaises(ValueError):
            Limits(1, 1, float("inf"))
        lim = Limits.from_authorization({"max_steps": 3, "max_tokens": 4, "max_seconds": 5, "max_retries": 1})
        self.assertEqual((lim.max_steps, lim.max_retries), (3, 1))


class TestRetry(Base):
    def test_one_retry_after_diagnosis_matches_continuous(self):
        expected = self.continuous(12)
        t = Flaky(fail_at={7}, total_steps=12)
        r = run(t, 12, big(20, retries=1), self.dir / "c", checkpoint_every=3,
                diagnose=lambda exc: "transitório: %s" % exc)
        self.assertEqual(r["run_state"], "COMPLETED", r)
        self.assertEqual(r["observed"]["retries"], 1)
        self.assertEqual(r["observed"]["steps"], 13)  # passo 7 refeito conta no orçamento
        self.assertEqual([e["event"] for e in r["events"]].count("retry"), 1)
        self.assertEqual(t.state_dict(), expected)  # voltou ao checkpoint 6, sem estado parcial

    def test_no_retry_without_diagnosis(self):
        for diag in (None, lambda e: "", lambda e: "   ", lambda e: None):
            with self.subTest(diag=diag):
                d = Path(tempfile.mkdtemp(dir=self.dir))
                r = run(Flaky(fail_at={2}, total_steps=6), 6, big(6, retries=1), d, diagnose=diag)
                self.assertEqual(r["run_state"], "FAILED")
                self.assertIn("sem diagnóstico", r["reason"])

    def test_second_failure_after_retry_fails(self):
        r = run(Flaky(fail_at={2}, persistent=True, total_steps=6), 6, big(6, retries=1), self.dir / "c",
                diagnose=lambda e: "tentar de novo")
        self.assertEqual(r["run_state"], "FAILED")
        self.assertEqual(r["observed"]["retries"], 1)
        self.assertIn("teto de retry", r["reason"])

    def test_failed_run_does_not_checkpoint_partial_state(self):
        r = run(Flaky(fail_at={4}, total_steps=6), 6, big(6), self.dir / "c", checkpoint_every=2)
        self.assertEqual(r["run_state"], "FAILED")
        latest = ck.load_latest(self.dir / "c")[0]
        self.assertEqual(latest["step"], 4)
        self.assertEqual(latest["model"]["w"], latest["model"]["w"])  # não é NaN

    def test_replayed_steps_count_against_budget(self):
        r = run(Flaky(fail_at={7}, total_steps=12), 12, big(12, retries=1), self.dir / "c", checkpoint_every=3,
                diagnose=lambda e: "transitório")
        self.assertEqual(r["run_state"], "BLOCKED")
        self.assertEqual(r["observed"]["steps"], 12)

    def test_zero_retries_authorized_means_no_retry(self):
        r = run(Flaky(fail_at={1}, total_steps=4), 4, big(4, retries=0), self.dir / "c",
                diagnose=lambda e: "diagnóstico")
        self.assertEqual((r["run_state"], r["observed"]["retries"]), ("FAILED", 0))


if __name__ == "__main__":
    unittest.main()
