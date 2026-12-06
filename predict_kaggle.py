"""Offline generation of model predictions, baseline or LoRA adapter.
Examples:
 python predict_kaggle.py --model unsloth/Qwen3.5-2B --out baseline.jsonl --limit 100
 python predict_kaggle.py --model /kaggle/working/engmath_adapter --out finetuned.jsonl --limit 100
"""
import argparse,json,os
from pathlib import Path
os.environ.setdefault("TOKENIZERS_PARALLELISM","false")

def text_tokenizer(tok):
    """Qwen3.5 é VLM unificado: o Unsloth atual devolve um Processor, cujo 1º argumento posicional é `images`.
    Para texto puro usamos o tokenizer interno (smoke #9, tentativa 2: o prompt foi lido como imagem)."""
    return getattr(tok,"tokenizer",None) or tok

def select_rows(rows,ids_path=None,limit=0):
    """Baseline e tuned leem a MESMA lista fixa de IDs, nessa ordem; id ausente ou duplicado é erro."""
    if ids_path:
        wanted=json.loads(Path(ids_path).read_text(encoding="utf-8"))["ids"]
        by_id={r["id"]:r for r in rows}
        missing=[i for i in wanted if i not in by_id]
        if missing or len(set(wanted))!=len(wanted):raise SystemExit("IDs ausentes no split ou duplicados: %s"%missing[:5])
        return [by_id[i] for i in wanted]
    return rows[:limit] if limit>0 else rows

def main():
    p=argparse.ArgumentParser();p.add_argument("--model",default="unsloth/Qwen3.5-2B")
    p.add_argument("--split",default="data/test.jsonl")
    p.add_argument("--out",default="predictions.jsonl")
    p.add_argument("--limit",type=int,default=100)
    p.add_argument("--context",type=int,default=2048)
    p.add_argument("--ids",help="JSON de scripts/smoke_01a.py subset: usa exatamente esses IDs, nessa ordem")
    p.add_argument("--max-new-tokens",type=int,default=600)
    a=p.parse_args()
    import torch
    from unsloth import FastLanguageModel
    from engmath.generate import SYSTEM
    model,tokenizer=FastLanguageModel.from_pretrained(
        model_name=a.model,max_seq_length=a.context,load_in_16bit=True,
        load_in_4bit=False,dtype=torch.float16)
    FastLanguageModel.for_inference(model)
    tok=text_tokenizer(tokenizer)
    print("Tokenizer:",type(tokenizer).__name__,"-> texto:",type(tok).__name__,"| dtype:",next(model.parameters()).dtype)
    rows=[json.loads(x) for x in Path(a.split).read_text(encoding="utf-8").splitlines() if x.strip()]
    rows=select_rows(rows,a.ids,a.limit)
    with open(a.out,"w",encoding="utf-8") as f:
        for index,row in enumerate(rows,1):
            messages=[{"role":"system","content":SYSTEM},{"role":"user","content":row["prompt"]}]
            formatted=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
            toks=tok(text=formatted,return_tensors="pt").to(model.device)
            with torch.inference_mode():
                gen=model.generate(**toks,max_new_tokens=a.max_new_tokens,do_sample=False,
                                   pad_token_id=tok.eos_token_id)
            new=gen[0][toks["input_ids"].shape[1]:]
            raw=tok.decode(new,skip_special_tokens=True).strip()
            # Truncada = esgotou max_new_tokens (conservador: conta mesmo se o último token for EOS).
            # O pareamento (scripts/smoke_01a.py pair) reprova o smoke se houver qualquer completion truncada.
            hit=len(new)>=a.max_new_tokens
            f.write(json.dumps({"id":row["id"],"response":raw,"generated_tokens":int(len(new)),
                                "max_new_tokens":a.max_new_tokens,"hit_max_new_tokens":hit},ensure_ascii=False)+"\n")
            if index % 25 == 0:print("Predições",index,"/",len(rows))
    print("Salvo:",a.out)
if __name__=="__main__":main()
