"""Testes de aceitação da issue #23 (01C): política dimensional PANEL_MDF_V2.

Escritos antes da implementação, por sessão independente do executor. São
caixa-preta: usam só a API pública combinada (ver ACCEPTANCE_CONTRACT_01C.md)
e um oráculo próprio em ``fractions.Fraction``. O valor de ``RESOLUTION_MM`` é
decisão do ADR; os testes são paramétricos nele.

Rodar (raiz do repositório):
  python -m unittest discover -s tests/policies -v
"""
import hashlib
import importlib
import json
import random
import re
import sys
import unittest
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engmath import engine as v1  # noqa: E402

# Hash de comportamento da V1 sobre a amostra de _v1_sample(); calculado na
# base 798924f. Se mudar, a V1 foi alterada (proibido pela #23).
V1_BEHAVIOR_SHA256 = "6e9f370ce17292e303d53db6d6191de716a92679c965d25c9d2d12daf5577de9"

ANCHOR = {
    "width_mm": 1000, "height_mm": 2200, "depth_mm": 600, "panel_mm": 18,
    "assembly": "entre_laterais", "back_mm": 3, "dividers": 2,
    "shelves_per_bay": 2, "doors": 3, "gap_mm": 3,
    "panel_cost_m2": 150, "back_cost_m2": 50, "edge_cost_m": 7, "waste_pct": 10,
}


def _v2():
    return importlib.import_module("engmath.policies.panel_mdf_v2")


def _v1_sample():
    rng = random.Random(2301)
    out = []
    for _ in range(400):
        spec = {
            "width_mm": rng.randint(250, 2450), "height_mm": rng.randint(400, 2650),
            "depth_mm": rng.randint(150, 850), "panel_mm": rng.choice([15, 18, 25, 40]),
            "assembly": rng.choice(["entre_laterais", "tampo_sobre_laterais", "outro"]),
            "back_mm": rng.choice([0, 3, 6]), "dividers": rng.randint(0, 4),
            "shelves_per_bay": rng.randint(0, 6), "doors": rng.randint(0, 5),
            "gap_mm": rng.choice([2, 3, 4, 5, 6]),
            "panel_cost_m2": rng.choice([75, 150, 260]), "back_cost_m2": rng.choice([35, 100]),
            "edge_cost_m": rng.choice([2, 7, 12]), "waste_pct": rng.choice([0, 10, 30, 31]),
        }
        out.append(spec)
    return out


def _v1_outcome(spec):
    try:
        return v1.calculate_cabinet(spec)
    except v1.ValidationError:
        return "ValidationError"


def _oracle_split(total, n, res):
    """Multiconjunto esperado, em Fraction, independente da implementação."""
    total, res = Fraction(total), Fraction(res)
    units = total / res
    assert units.denominator == 1
    base, extra = divmod(int(units), n)
    return [(base + 1) * res] * extra + [base * res] * (n - extra)


def _frac(x):
    if isinstance(x, (Fraction, int)) and not isinstance(x, bool):
        return Fraction(x)
    return Fraction(Decimal(str(x)))


def _on_grid(value, res):
    return (_frac(value) / Fraction(res)).denominator == 1


class V1Frozen(unittest.TestCase):
    def test_v1_behavior_unchanged(self):
        blob = json.dumps([_v1_outcome(s) for s in _v1_sample()], sort_keys=True, ensure_ascii=True)
        self.assertEqual(hashlib.sha256(blob.encode()).hexdigest(), V1_BEHAVIOR_SHA256)

    def test_v1_identity_and_legacy_anchor(self):
        self.assertEqual(v1.POLICY_VERSION, "PANEL_MDF_V1")
        r = v1.calculate_cabinet(ANCHOR)
        self.assertEqual(r["policy"], "PANEL_MDF_V1")
        # A V1 continua emitindo a dízima; é exatamente o que a V2 resolve.
        self.assertTrue(r["dimensions"]["opening_width_mm"].startswith("309.3333333"))

    def test_v2_import_does_not_change_v1(self):
        before = [_v1_outcome(s) for s in _v1_sample()[:50]]
        _v2().calculate_cabinet_v2(dict(ANCHOR))
        self.assertEqual(before, [_v1_outcome(s) for s in _v1_sample()[:50]])


class PolicyConstants(unittest.TestCase):
    def test_declared_constants(self):
        m = _v2()
        self.assertEqual(m.POLICY_VERSION, "PANEL_MDF_V2")
        for name in ("RESOLUTION_MM", "TOLERANCE_MM"):
            self.assertIsInstance(getattr(m, name), Decimal, name)
        res = m.RESOLUTION_MM
        self.assertTrue(Decimal(0) < res <= Decimal(1))
        self.assertEqual((Fraction(1) / Fraction(res)).denominator, 1, "1 mm deve ser múltiplo da resolução")
        self.assertGreaterEqual(m.TOLERANCE_MM, res)
        self.assertLessEqual(m.TOLERANCE_MM, Decimal(1))


class SplitEven(unittest.TestCase):
    def setUp(self):
        self.m = _v2()
        self.res = self.m.RESOLUTION_MM

    def _check(self, total, n):
        got = self.m.split_even(total, n)
        self.assertEqual(len(got), n)
        for g in got:
            self.assertIsInstance(g, Decimal)
            self.assertTrue(_on_grid(g, self.res), (total, n, got))
        fr = [Fraction(g) for g in got]
        self.assertEqual(sum(fr), Fraction(total), "conservação exata")
        self.assertEqual(sorted(fr, reverse=True), _oracle_split(total, n, self.res), (total, n))
        self.assertEqual(fr, sorted(fr, reverse=True), "sobras vão para os primeiros itens")
        self.assertLessEqual(max(fr) - min(fr), Fraction(self.res))
        exact = Fraction(total) / n
        for f in fr:
            self.assertLess(abs(f - exact), Fraction(self.res))
            self.assertLessEqual(abs(f - exact), Fraction(self.m.TOLERANCE_MM))

    def test_anchor_1000mm_two_dividers(self):
        total = Decimal(1000) - 4 * Decimal(18)
        self.assertEqual(total, Decimal(928))
        self._check(total, 3)
        got = self.m.split_even(total, 3)
        self.assertNotEqual(len(set(got)), 1, "928/3 não cabe em grade <= 1 mm sem sobra")

    def test_exact_division_is_untouched(self):
        self.assertEqual([Fraction(x) for x in self.m.split_even(Decimal(900), 3)], [Fraction(300)] * 3)
        self.assertEqual([Fraction(x) for x in self.m.split_even(Decimal(573), 1)], [Fraction(573)])

    def test_int_total_accepted(self):
        self.assertEqual([Fraction(x) for x in self.m.split_even(928, 3)],
                         [Fraction(x) for x in self.m.split_even(Decimal(928), 3)])

    def test_property_sweep(self):
        rng = random.Random(23)
        steps_per_mm = int(Fraction(1) / Fraction(self.res))
        for _ in range(600):
            n = rng.randint(1, 9)
            total = Decimal(rng.randint(100 * steps_per_mm, 2400 * steps_per_mm)) * self.res
            self._check(total, n)

    def test_every_remainder_class(self):
        for n in range(1, 8):
            for k in range(n):
                self._check((Decimal(300 * n) + k * self.res), n)

    def test_deterministic(self):
        self.assertEqual(self.m.split_even(Decimal(928), 3), self.m.split_even(Decimal(928), 3))

    def test_rejects_bad_input(self):
        off = Decimal(928) + self.res / 2
        bad = [(off, 3), (Decimal(-1), 2), (Decimal(0), 2), (Decimal(928), 0), (Decimal(928), -1), (Decimal(928), True),
               (Decimal(928), 2.5), (Decimal("NaN"), 2), (Decimal("Infinity"), 2), (None, 2), ("abc", 2)]
        for total, n in bad:
            with self.subTest(total=total, n=n):
                with self.assertRaises(v1.ValidationError):
                    self.m.split_even(total, n)


class CabinetV2(unittest.TestCase):
    def setUp(self):
        self.m = _v2()
        self.res = self.m.RESOLUTION_MM

    def _valid_specs(self):
        rng = random.Random(3407)
        specs = [dict(ANCHOR)]
        while len(specs) < 150:
            s = {
                "width_mm": rng.randint(400, 2300), "height_mm": rng.randint(600, 2480),
                "depth_mm": rng.randint(300, 760), "panel_mm": rng.choice([15, 18, 25]),
                "assembly": rng.choice(["entre_laterais", "tampo_sobre_laterais"]),
                "back_mm": rng.choice([0, 3, 6]), "dividers": rng.randint(0, 3),
                "shelves_per_bay": rng.randint(0, 6), "doors": rng.randint(0, 4),
                "gap_mm": rng.choice([2, 3, 4, 5]), "panel_cost_m2": 150, "back_cost_m2": 50,
                "edge_cost_m": 7, "waste_pct": 10,
            }
            if _v1_outcome(s) != "ValidationError":
                specs.append(s)
        return specs

    def test_anchor_case(self):
        r = self.m.calculate_cabinet_v2(dict(ANCHOR))
        self.assertEqual(r["policy"], "PANEL_MDF_V2")
        self.assertEqual(_frac(r["resolution_mm"]), Fraction(self.res))
        self.assertEqual(_frac(r["tolerance_mm"]), Fraction(self.m.TOLERANCE_MM))
        bays = [_frac(b) for b in r["dimensions"]["bays_mm"]]
        self.assertEqual(len(bays), 3)
        self.assertEqual(sum(bays), 928)
        self.assertEqual(sorted(bays, reverse=True), _oracle_split(928, 3, self.res))
        doors = [_frac(d) for d in r["dimensions"]["door_widths_mm"]]
        self.assertEqual(len(doors), 3)
        self.assertEqual(sum(doors) + 3 * 4, 1000)

    def test_invariants_over_valid_domain(self):
        for s in self._valid_specs():
            with self.subTest(spec=s):
                r = self.m.calculate_cabinet_v2(dict(s))
                W, t, n = s["width_mm"], s["panel_mm"], s["dividers"]
                dims = r["dimensions"]
                bays = [_frac(b) for b in dims["bays_mm"]]
                self.assertTrue(all(isinstance(b, str) for b in dims["bays_mm"]))
                self.assertEqual(len(bays), n + 1)
                self.assertEqual(sum(bays) + (n + 2) * t, W)
                self.assertEqual(sorted(bays, reverse=True), _oracle_split(W - (n + 2) * t, n + 1, self.res))
                exact = Fraction(W - (n + 2) * t, n + 1)
                self.assertTrue(all(abs(b - exact) <= Fraction(self.m.TOLERANCE_MM) for b in bays))
                doors = [_frac(d) for d in dims["door_widths_mm"]]
                self.assertEqual(len(doors), s["doors"])
                if s["doors"]:
                    self.assertEqual(sum(doors) + s["gap_mm"] * (s["doors"] + 1), W)
                    self.assertEqual(sorted(doors, reverse=True),
                                     _oracle_split(W - s["gap_mm"] * (s["doors"] + 1), s["doors"], self.res))
                # Toda medida emitida está na grade: nenhuma dízima.
                measures = []
                for v in dims.values():
                    measures.extend(v if isinstance(v, list) else [v])
                for p in r["pieces"]:
                    measures.extend(p[k] for k in ("length_mm", "width_mm", "thickness_mm", "edge_band_per_part_mm"))
                for mm in measures:
                    self.assertIsInstance(mm, str)
                    self.assertTrue(_on_grid(mm, self.res), mm)
                # Prateleiras: por vão, largura = vão - 4, profundidade = D - 20.
                shelves = Counter()
                for p in r["pieces"]:
                    if p["part"] == "prateleira":
                        self.assertEqual(_frac(p["width_mm"]), s["depth_mm"] - 20)
                        shelves[_frac(p["length_mm"])] += p["qty"]
                expected = Counter()
                for b in bays:
                    if s["shelves_per_bay"]:
                        expected[b - 4] += s["shelves_per_bay"]
                self.assertEqual(shelves, expected)
                door_pieces = Counter()
                for p in r["pieces"]:
                    if p["part"] == "porta_sobreposta":
                        self.assertEqual(_frac(p["length_mm"]), s["height_mm"] - 2 * s["gap_mm"])
                        door_pieces[_frac(p["width_mm"])] += p["qty"]
                self.assertEqual(door_pieces, Counter(doors))
                self.assertEqual(r["totals"]["pieces"], sum(p["qty"] for p in r["pieces"]))

    def test_equals_v1_where_v1_is_exact(self):
        hits = 0
        for s in self._valid_specs():
            a = v1.calculate_cabinet(s)
            door_ok = True
            if s["doors"]:
                door_ok = _on_grid(Fraction(s["width_mm"] - s["gap_mm"] * (s["doors"] + 1), s["doors"]), self.res)
            bay_ok = _on_grid(Fraction(s["width_mm"] - (s["dividers"] + 2) * s["panel_mm"], s["dividers"] + 1), self.res)
            if not (door_ok and bay_ok):
                continue
            hits += 1
            b = self.m.calculate_cabinet_v2(dict(s))
            common = set(a["dimensions"]) & set(b["dimensions"])
            self.assertGreaterEqual(len(common), 4)
            for k in common:
                self.assertEqual(b["dimensions"][k], a["dimensions"][k], (s, k))
            self.assertEqual({_frac(x) for x in b["dimensions"]["bays_mm"]},
                             {_frac(a["dimensions"]["opening_width_mm"])})
            canon = lambda ps: sorted(json.dumps(p, sort_keys=True) for p in ps)  # noqa: E731
            self.assertEqual(canon(b["pieces"]), canon(a["pieces"]), s)
            self.assertEqual(b["totals"], a["totals"], s)
        self.assertGreater(hits, 10)

    def test_rejects_what_v1_rejects_and_off_grid_inputs(self):
        for s in _v1_sample()[:200]:
            if _v1_outcome(s) == "ValidationError":
                with self.subTest(spec=s), self.assertRaises(v1.ValidationError):
                    self.m.calculate_cabinet_v2(dict(s))
        half = self.res / 2
        for key in ("width_mm", "height_mm", "depth_mm"):
            bad = dict(ANCHOR)
            bad[key] = Decimal(ANCHOR[key]) + half
            with self.subTest(off_grid=key), self.assertRaises(v1.ValidationError):
                self.m.calculate_cabinet_v2(bad)
        with self.assertRaises(v1.ValidationError):
            self.m.calculate_cabinet_v2({k: v for k, v in ANCHOR.items() if k != "depth_mm"})

    def test_deterministic_and_does_not_mutate_input(self):
        s = dict(ANCHOR)
        a = self.m.calculate_cabinet_v2(s)
        self.assertEqual(s, ANCHOR)
        self.assertEqual(a, self.m.calculate_cabinet_v2(dict(ANCHOR)))
        json.dumps(a)  # serializável

    def test_scope_warnings_keep_v1_and_deny_fabrication(self):
        a = v1.calculate_cabinet(ANCHOR)["scope_warnings"]
        b = self.m.calculate_cabinet_v2(dict(ANCHOR))["scope_warnings"]
        for w in a:
            self.assertIn(w, b)
        extra = [w for w in b if w not in a]
        self.assertTrue(any("fabrica" in w.lower() for w in extra), extra)


class Governance(unittest.TestCase):
    def test_single_adr_for_v2_indexed(self):
        adr_dir = ROOT / "docs" / "adr"
        hits = [p for p in sorted(adr_dir.glob("*.md"))
                if p.name != "README.md" and "PANEL_MDF_V2" in p.read_text(encoding="utf-8")]
        self.assertEqual(len(hits), 1, [p.name for p in hits])
        text = hits[0].read_text(encoding="utf-8")
        self.assertRegex(text, r"Status:\s*(PROPOSTO|ACEITO|VALIDADO)\b")
        self.assertIn(str(self._resolution()), text.replace(",", "."))
        self.assertIn(hits[0].name, (adr_dir / "README.md").read_text(encoding="utf-8"))

    def _resolution(self):
        return _v2().RESOLUTION_MM

    def test_policy_lives_in_exclusive_path(self):
        self.assertTrue((ROOT / "engmath" / "policies" / "panel_mdf_v2.py").is_file())
        src = (ROOT / "engmath" / "policies" / "panel_mdf_v2.py").read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"^\s*(import|from)\s+(numpy|torch)\b", src, re.M), "política é stdlib/Decimal")


if __name__ == "__main__":
    unittest.main()
