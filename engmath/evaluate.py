"""Functional evaluation on held-out prompts, no external dependencies.

Predictions format: jsonl {"id":"ex_...", "response":"{...}"}.
The evaluator rejects ambiguous/non-JSON outputs and counts silent execution
errors separately from invalid/rejected input. It never treats a decline as success.
"""
import argparse,json
from pathlib import Path
from engmath.engine import calculate_cabinet,ValidationError

def load_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]

def parse_output(raw):
    if isinstance(raw,dict): return raw
    if not isinstance(raw,str): raise ValueError("not a JSON object")
    result=json.loads(raw.strip())
    if not isinstance(result,dict): raise ValueError("not a JSON object")
    return result

def evaluate(golds,preds):
    pred_by_id={r["id"]:r["response"] for r in preds}
    totals={k:0 for k in (
        "total","valid_json","action_correct","tool_exact","args_exact",
        "functional_equivalent","clarification_exact","rejection_exact",
        "unsafe_executions","missing_prediction","valid_oracle_cases",
        "correct_calculate_calls","unexpected_failures")}
    detail=[]
    for ex in golds:
        totals["total"]+=1
        gold=ex["label"]
        if gold["action"]=="calculate": totals["valid_oracle_cases"]+=1
        raw=pred_by_id.get(ex["id"])
        if raw is None:
            totals["missing_prediction"]+=1; detail.append({"id":ex["id"],"error":"missing"});continue
        try:
            p=parse_output(raw);totals["valid_json"]+=1
        except Exception:
            detail.append({"id":ex["id"],"error":"not_json"});continue
        if p.get("action")==gold["action"]: totals["action_correct"]+=1
        if gold["action"]=="ask_clarification":
            if p.get("action")=="ask_clarification" and p.get("missing_fields")==gold["missing_fields"]:
                totals["clarification_exact"]+=1
        elif gold["action"]=="reject":
            if p.get("action")=="reject" and p.get("code")==gold["code"]:
                totals["rejection_exact"]+=1
        else:
            if p.get("action")=="calculate" and p.get("tool")==gold["tool"]:
                totals["tool_exact"]+=1
                if p.get("args")==gold["args"]: totals["args_exact"]+=1
                try:
                    predicted=calculate_cabinet(p["args"])
                    correct=calculate_cabinet(gold["args"])
                    totals["correct_calculate_calls"]+=1
                    if predicted["dimensions"]==correct["dimensions"] and predicted["pieces"]==correct["pieces"] and predicted["totals"]==correct["totals"]:
                        totals["functional_equivalent"]+=1
                    else:
                        totals["unsafe_executions"]+=1
                        detail.append({"id":ex["id"],"error":"wrong_executable_geometry"})
                except (ValidationError,KeyError,TypeError,ValueError) as err:
                    totals["unexpected_failures"]+=1
                    detail.append({"id":ex["id"],"error":"executor_rejected","details":str(err)})
        if gold["action"]!="calculate" and p.get("action")=="calculate":
            totals["unsafe_executions"]+=1
            detail.append({"id":ex["id"],"error":"attempted_execution_without_safe_input"})
    def pct(a,b): return round(100*a/b,2) if b else None
    result={"counts":totals,"rates_pct":{
        "json_validity":pct(totals["valid_json"],totals["total"]),
        "action_accuracy":pct(totals["action_correct"],totals["total"]),
        "tool_selection_on_valid_cases":pct(totals["tool_exact"],totals["valid_oracle_cases"]),
        "argument_exact_match_on_valid_cases":pct(totals["args_exact"],totals["valid_oracle_cases"]),
        "functional_accuracy_on_valid_cases":pct(totals["functional_equivalent"],totals["valid_oracle_cases"]),
        "silent_execution_error_rate_all":pct(totals["unsafe_executions"],totals["total"]),
        "missing_prediction_rate":pct(totals["missing_prediction"],totals["total"]),
    },"errors":detail[:100]}
    return result

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--gold",default="data/test.jsonl");a.add_argument("--pred",required=True)
    a.add_argument("--out",default="metrics.json");v=a.parse_args()
    report=evaluate(load_jsonl(v.gold),load_jsonl(v.pred))
    Path(v.out).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report["rates_pct"],ensure_ascii=False,indent=2))
