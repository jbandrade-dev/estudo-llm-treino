"""Offline generation of model predictions, baseline or LoRA adapter.
Examples:
 python predict_kaggle.py --model unsloth/Qwen3.5-2B --out baseline.jsonl --limit 100
 python predict_kaggle.py --model /kaggle/working/engmath_adapter --out finetuned.jsonl --ids ids.json --batch-size 16
"""
import argparse,json,os,time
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

def equal_length_batches(lengths,batch_size):
    """Lotes só de prompts com o MESMO número de tokens: sem padding, a saída gulosa de cada linha não depende
    do lote. Isso importa no Qwen3.5, que tem camadas lineares recorrentes (Gated DeltaNet) em que tokens de
    padding à esquerda entrariam no estado. Ordem determinística: primeira ocorrência de cada comprimento.
    Devolve listas de índices; cada índice aparece exatamente uma vez."""
    if batch_size<1:raise ValueError("batch_size >= 1")
    groups={}
    for i,n in enumerate(lengths):groups.setdefault(n,[]).append(i)
    out=[]
    for idxs in groups.values():
        for k in range(0,len(idxs),batch_size):out.append(idxs[k:k+batch_size])
    return out

def trim_generated(new_ids,eos_ids,pad_id):
    """Tokens gerados de uma linha até o 1º EOS (inclusive) e sem o padding que o generate põe depois do EOS
    quando outras linhas do lote ainda geram. Com lote 1 é a sequência inteira, como antes."""
    out=[]
    for t in new_ids:
        out.append(t)
        if t in eos_ids:break
    else:
        while out and pad_id is not None and out[-1]==pad_id and pad_id not in eos_ids:out.pop()
    return out

def record(row_id,raw,n_tokens,max_new_tokens,seconds,batch_rows):
    # Truncada = esgotou max_new_tokens (conservador: conta mesmo se o último token for EOS).
    # O pareamento (scripts/smoke_01a.py pair) reprova se houver qualquer completion truncada.
    return {"id":row_id,"response":raw,"generated_tokens":int(n_tokens),"max_new_tokens":max_new_tokens,
            "hit_max_new_tokens":n_tokens>=max_new_tokens,"batch_seconds":round(seconds,3),"batch_rows":batch_rows}

def main():
    p=argparse.ArgumentParser();p.add_argument("--model",default="unsloth/Qwen3.5-2B")
    p.add_argument("--split",default="data/test.jsonl")
    p.add_argument("--out",default="predictions.jsonl")
    p.add_argument("--limit",type=int,default=100)
    p.add_argument("--context",type=int,default=2048)
    p.add_argument("--ids",help="JSON de scripts/smoke_01a.py subset: usa exatamente esses IDs, nessa ordem")
    p.add_argument("--max-new-tokens",type=int,default=600)
    p.add_argument("--batch-size",type=int,default=1,help="lotes só de prompts com o mesmo comprimento (sem padding)")
    a=p.parse_args()
    import torch
    from unsloth import FastLanguageModel
    from engmath.generate import SYSTEM
    model,tokenizer=FastLanguageModel.from_pretrained(
        model_name=a.model,max_seq_length=a.context,load_in_16bit=True,
        load_in_4bit=False,dtype=torch.float16)
    FastLanguageModel.for_inference(model)
    tok=text_tokenizer(tokenizer)
    print("Tokenizer:",type(tokenizer).__name__,"-> texto:",type(tok).__name__,"| dtype:",next(model.parameters()).dtype,
          "| batch:",a.batch_size)
    rows=[json.loads(x) for x in Path(a.split).read_text(encoding="utf-8").splitlines() if x.strip()]
    rows=select_rows(rows,a.ids,a.limit)
    prompts=[]
    for row in rows:
        messages=[{"role":"system","content":SYSTEM},{"role":"user","content":row["prompt"]}]
        formatted=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        prompts.append(tok(text=formatted)["input_ids"])
    eos_ids={tok.eos_token_id} if tok.eos_token_id is not None else set()
    gen_eos=getattr(getattr(model,"generation_config",None),"eos_token_id",None)
    if isinstance(gen_eos,int):eos_ids.add(gen_eos)
    elif gen_eos:eos_ids.update(gen_eos)
    pad_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    results=[None]*len(rows)
    batches=equal_length_batches([len(x) for x in prompts],a.batch_size)
    done=0
    for b in batches:
        input_ids=torch.tensor([prompts[i] for i in b],device=model.device)
        start=time.monotonic()
        with torch.inference_mode():
            gen=model.generate(input_ids=input_ids,attention_mask=torch.ones_like(input_ids),
                               max_new_tokens=a.max_new_tokens,do_sample=False,pad_token_id=pad_id)
        seconds=time.monotonic()-start
        for j,i in enumerate(b):
            new=trim_generated(gen[j][input_ids.shape[1]:].tolist(),eos_ids,pad_id)
            raw=tok.decode(new,skip_special_tokens=True).strip()
            results[i]=record(rows[i]["id"],raw,len(new),a.max_new_tokens,seconds,len(b))
        done+=len(b)
        if done//25!=(done-len(b))//25:print("Predições",done,"/",len(rows),flush=True)
    with open(a.out,"w",encoding="utf-8") as f:
        for r in results:f.write(json.dumps(r,ensure_ascii=False)+"\n")
    print("Salvo:",a.out,"| lotes:",len(batches))
if __name__=="__main__":main()
