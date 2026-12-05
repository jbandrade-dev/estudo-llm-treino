"""Orçamento/autorização (#8): recusa sem autorização, acima do orçamento, retry > 1 e custo pago."""

import sys
import unittest
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tests.compute.helpers import AUTH, CPU_JOB, DEL, GPU_JOB, auth, job  # noqa: F401

from harness.compute import budget


def codes(res):
    return {e["code"] for e in res["errors"]}


class TestBudget(unittest.TestCase):
    def test_cpu_smoke_within_budget_allowed(self):
        res = budget.check_budget(job(), auth())
        self.assertEqual(res, {"status": "ALLOW", "errors": []})

    def test_missing_authorization_refused(self):
        self.assertIn("E_NO_AUTHORIZATION", codes(budget.check_budget(job(), None)))
        self.assertEqual(budget.check_budget(job(), None)["status"], "REFUSED")

    def test_placeholder_or_blank_source_refused(self):
        for src in ("", "   ", "TODO", "n/a", None, 3):
            with self.subTest(src=src):
                self.assertIn("E_NO_AUTHORIZATION", codes(budget.check_budget(job(), auth(source=src))))

    def test_each_request_above_budget_refused(self):
        cases = {"steps": 31, "tokens": 10001, "seconds": 901, "retries": 2}
        a = auth(max_retries=1)
        for field, value in cases.items():
            with self.subTest(field=field):
                res = budget.check_budget(job(**{field: value}), a)
                self.assertEqual(res["status"], "REFUSED")
                self.assertTrue(any(e["field"] == field for e in res["errors"]), res)

    def test_exact_limit_allowed(self):
        res = budget.check_budget(job(steps=30, tokens=10000, seconds=900), auth())
        self.assertEqual(res["status"], "ALLOW", res)

    def test_gpu_without_gpu_authorization_refused(self):
        for device in ("cuda", "kaggle"):
            with self.subTest(device=device):
                res = budget.check_budget(job(GPU_JOB, device=device), auth(gpu_authorized=False, max_seconds=1800))
                self.assertIn("E_GPU_NOT_AUTHORIZED", codes(res))

    def test_gpu_smoke_ceiling_30_steps_and_30_minutes(self):
        a = auth(gpu_authorized=True, max_steps=100, max_seconds=4000, max_tokens=10 ** 6)
        self.assertIn("E_SMOKE_CEILING", codes(budget.check_budget(job(GPU_JOB, steps=31), a)))
        self.assertIn("E_SMOKE_CEILING", codes(budget.check_budget(job(GPU_JOB, seconds=1801), a)))
        self.assertEqual(budget.check_budget(job(GPU_JOB, steps=30, seconds=1800), a)["status"], "ALLOW")
        # treino explícito não tem teto de smoke, só a autorização
        self.assertEqual(budget.check_budget(job(GPU_JOB, mode="train", steps=100, seconds=4000), a)["status"], "ALLOW")

    def test_cpu_smoke_ceiling_15_minutes_even_if_authorized(self):
        res = budget.check_budget(job(seconds=901), auth(max_seconds=5000))
        self.assertIn("E_SMOKE_CEILING", codes(res))

    def test_retry_ceiling_is_one(self):
        self.assertIn("E_RETRY_CEILING", codes(budget.check_budget(job(retries=0), auth(max_retries=2))))

    def test_any_paid_cost_refused_including_tiny_decimal(self):
        for cost in (1, 0.01, Decimal("1E-19")):
            with self.subTest(cost=cost):
                self.assertIn("E_PAID_COST", codes(budget.check_budget(job(), auth(max_cost=cost))))
        self.assertEqual(budget.check_budget(job(), auth(max_cost=Decimal("0E-5")))["status"], "ALLOW")

    def test_type_confusion_refused(self):
        bad_auth = [auth(max_steps=True), auth(max_steps=1.0), auth(max_seconds=float("nan")),
                    auth(max_seconds=float("inf")), auth(max_tokens=-1), auth(gpu_authorized="true"),
                    auth(max_steps=Decimal("30"))]
        for a in bad_auth:
            with self.subTest(a=a):
                self.assertEqual(budget.check_budget(job(), a)["status"], "REFUSED")
        bad_jobs = [job(steps=True), job(seconds=0), job(seconds=float("nan")), job(device="tpu"),
                    job(mode="long"), job(schema_version="compute_job/2"), job(steps=DEL), job(dtype="int8"),
                    job(measured_tokens_per_second=0)]
        for j in bad_jobs:
            with self.subTest(j=j):
                self.assertIn("E_JOB_FIELD", codes(budget.check_budget(j, auth())))

    def test_missing_limit_field_refused(self):
        for field in ("max_steps", "max_tokens", "max_seconds", "max_retries", "max_cost"):
            a = auth()
            del a[field]
            with self.subTest(field=field):
                self.assertIn("E_AUTH_FIELD", codes(budget.check_budget(job(), a)))

    def test_unknown_fields_refused_but_x_extensions_allowed(self):
        self.assertIn("E_AUTH_FIELD", codes(budget.check_budget(job(), auth(max_gpus=2))))
        self.assertIn("E_JOB_FIELD", codes(budget.check_budget(job(stepz=1), auth())))
        self.assertEqual(budget.check_budget(job(**{"x-note": 1}), auth(**{"x-ref": "a"}))["status"], "ALLOW")

    def test_measured_throughput_estimate_above_time_refused(self):
        res = budget.check_budget(job(tokens=48, seconds=10, measured_tokens_per_second=2), auth())
        self.assertIn("E_TIME_ESTIMATE", codes(res))
        res = budget.check_budget(job(tokens=48, seconds=30, measured_tokens_per_second=2), auth())
        self.assertEqual(res["status"], "ALLOW")

    def test_extract_authorization_from_run_manifest(self):
        a, errs = budget.extract_authorization({"schema_version": "run_manifest/1", "authorization": auth()})
        self.assertEqual((a, errs), (auth(), []))
        a, errs = budget.extract_authorization({"schema_version": "run_manifest/1"})
        self.assertIsNone(a)
        self.assertEqual(errs[0]["code"], "E_NO_AUTHORIZATION")
        self.assertEqual(budget.extract_authorization([1])[1][0]["code"], "E_NO_AUTHORIZATION")


if __name__ == "__main__":
    unittest.main()
