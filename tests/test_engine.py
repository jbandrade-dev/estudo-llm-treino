import unittest
from decimal import Decimal
from engmath.engine import calculate_cabinet,ValidationError
from engmath.evaluate import evaluate

SPEC={
    "width_mm":1200,"height_mm":2200,"depth_mm":600,"panel_mm":18,
    "assembly":"entre_laterais","back_mm":3,"dividers":1,
    "shelves_per_bay":2,"doors":2,"gap_mm":3,
    "panel_cost_m2":150,"back_cost_m2":50,"edge_cost_m":7,"waste_pct":10,
}

class CabinetTests(unittest.TestCase):
    def test_bom_geometry(self):
        result=calculate_cabinet(SPEC)
        self.assertEqual(result["policy"],"PANEL_MDF_V1")
        self.assertEqual(result["dimensions"]["opening_width_mm"],"573")
        self.assertEqual(result["dimensions"]["total_depth_with_back_and_doors_mm"],"621")
        p={r["part"]:r for r in result["pieces"]}
        self.assertEqual((p["prateleira"]["qty"],p["prateleira"]["length_mm"],p["prateleira"]["width_mm"]),(4,"569","580"))
        self.assertEqual((p["porta_sobreposta"]["qty"],p["porta_sobreposta"]["width_mm"]),(2,"595.5"))
        self.assertEqual(result["totals"]["pieces"],12)
        self.assertGreater(Decimal(result["totals"]["estimated_material_cost_brl"]),0)
    def test_two_assemblies(self):
        other=dict(SPEC,assembly="tampo_sobre_laterais")
        a=calculate_cabinet(other)
        p={r["part"]:r for r in a["pieces"]}
        self.assertEqual(p["lateral"]["length_mm"],"2164")
        self.assertEqual(p["tampo_base"]["length_mm"],"1200")
    def test_missing(self):
        with self.assertRaises(ValidationError):calculate_cabinet({k:v for k,v in SPEC.items() if k!="depth_mm"})
    def test_infeasible(self):
        with self.assertRaises(ValidationError):calculate_cabinet(dict(SPEC,width_mm=250))
    def test_reproducible(self):
        self.assertEqual(calculate_cabinet(SPEC),calculate_cabinet(SPEC))
    def test_eval_perfect(self):
        gold=[{"id":"1","label":{"action":"calculate","tool":"cabinet_cutlist_v1","args":SPEC}},
              {"id":"2","label":{"action":"ask_clarification","missing_fields":["gap_mm"]}}]
        import json
        pred=[{"id":"1","response":json.dumps(gold[0]["label"])},
              {"id":"2","response":json.dumps(gold[1]["label"])}]
        r=evaluate(gold,pred)
        self.assertEqual(r["rates_pct"]["functional_accuracy_on_valid_cases"],100)
        self.assertEqual(r["rates_pct"]["silent_execution_error_rate_all"],0)

if __name__=="__main__": unittest.main()
