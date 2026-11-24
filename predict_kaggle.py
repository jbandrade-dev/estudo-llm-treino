"""Offline generation of model predictions, baseline or LoRA adapter.
Examples:
 python predict_kaggle.py --model unsloth/Qwen3.5-2B --out baseline.jsonl --limit 100
 python predict_kaggle.py --model /kaggle/working/engmath_adapter --out finetuned.jsonl --limit 100
"""
import argparse,json,os
from pathlib import Path
os.environ.setdefault("TOKENIZERS_PARALLELISM","false")

def main():
    p=argparse.ArgumentParser();p.add_argument("--model",default="unsloth/Qwen3.5-2B")
    p.add_argument("--split",default="data/test.jsonl")
    p.add_argument("--out",default="predictions.jsonl")
    p.add_argument("--limit",type=int,default=100)
    p.add_argument("--context",type=int,default=2048)
    a=p.parse_args()
    import torch
    from unsloth import FastLanguageModel
    from engmath.generate import SYSTEM
    model,tokenizer=FastLanguageModel.from_pretrained(
        model_name=a.model,max_seq_length=a.context,load_in_16bit=True,
        load_in_4bit=False,dtype=torch.float16)
    FastLanguageModel.for_inference(model)
    rows=[json.loads(x) for x in Path(a.split).read_text(encoding="utf-8").splitlines() if x.strip()]
    if a.limit > 0:rows=rows[:a.limit]
    with open(a.out,"w",encoding="utf-8") as f:
        for index,row in enumerate(rows,1):
            messages=[{"role":"system","content":SYSTEM},{"role":"user","content":row["prompt"]}]
            formatted=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
            toks=tokenizer(formatted,return_tensors="pt").to(model.device)
            with torch.inference_mode():
                gen=model.generate(**toks,max_new_tokens=600,do_sample=False,
                                   pad_token_id=tokenizer.eos_token_id)
            raw=tokenizer.decode(gen[0][toks["input_ids"].shape[1]:],skip_special_tokens=True).strip()
            f.write(json.dumps({"id":row["id"],"response":raw},ensure_ascii=False)+"\n")
            if index % 25 == 0:print("Predições",index,"/",len(rows))
    print("Salvo:",a.out)
if __name__=="__main__":main()
