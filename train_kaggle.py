"""Kaggle T4 text-only supervised fine-tuning (LoRA FP16, no QLoRA).
Requires a current Unsloth/Transformers v5/TRL installation. No external
training is executed by the project author; run this in your Kaggle session.
"""
import argparse,inspect,json,os
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM","false")

def oversample(rows,factor):
    """01B rodada 2: repete `factor` vezes as linhas cujo rótulo NÃO é calculate (ask_clarification, reject).
    Só para o split de treino; ordem estável (o Trainer embaralha com a seed). factor 1 = igual à entrada."""
    if not isinstance(factor,int) or factor<1:raise ValueError("factor >= 1")
    out=[]
    for r in rows:
        out.extend([r]*(factor if r["label"]["action"]!="calculate" else 1))
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--train",default="data/train.jsonl")
    p.add_argument("--val",default="data/val.jsonl")
    p.add_argument("--model",default="unsloth/Qwen3.5-2B")
    p.add_argument("--output",default="/kaggle/working/engmath_adapter")
    p.add_argument("--max-steps",type=int,default=600)
    p.add_argument("--max-length",type=int,default=1536)
    p.add_argument("--lr",type=float,default=0.0001)
    p.add_argument("--history-out",help="JSON com log_history do Trainer (curvas de loss), runtime e pico de VRAM")
    p.add_argument("--save-steps",type=int,default=200)
    p.add_argument("--oversample-non-calculate",type=int,default=1,
                   help="repete N vezes as linhas de TREINO com rótulo ask_clarification/reject (1 = sem reforço)")
    args=p.parse_args()

    import torch
    if not torch.cuda.is_available():raise RuntimeError("Ative GPU T4 x2 no Kaggle")
    print("GPU:",torch.cuda.get_device_name(0),"BF16 suportado:",torch.cuda.is_bf16_supported())
    from unsloth import FastLanguageModel
    from trl import SFTTrainer,SFTConfig
    from datasets import Dataset
    from engmath.generate import SYSTEM

    model,tokenizer=FastLanguageModel.from_pretrained(
        model_name=args.model,max_seq_length=args.max_length,
        load_in_16bit=True,load_in_4bit=False,dtype=torch.float16,
    )
    # Qwen3.5 é VLM unificado: o Unsloth devolve um Processor. Texto puro usa o tokenizer interno (smoke #9).
    tok=getattr(tokenizer,"tokenizer",None) or tokenizer
    # Unsloth sobe Qwen3.5 para float32 quando FP16 não é suportado ("Using float32"). Mixed precision só segue o
    # dtype real dos pesos; nunca BF16 na T4.
    weight_dtype=next(model.parameters()).dtype
    use_fp16=weight_dtype==torch.float16
    print("Tokenizer:",type(tokenizer).__name__,"-> texto:",type(tok).__name__,"| pesos:",weight_dtype,"| fp16 AMP:",use_fp16)
    model=FastLanguageModel.get_peft_model(
        model,r=16,lora_alpha=16,lora_dropout=0,bias="none",
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
        use_gradient_checkpointing="unsloth",random_state=3407,
    )
    def data(path,factor=1):
        rows=[]
        with open(path,encoding="utf-8") as f:
            source=oversample([json.loads(line) for line in f if line.strip()],factor)
            for r in source:
                msgs=[{"role":"system","content":SYSTEM},{"role":"user","content":r["prompt"]}]
                prompt=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True,enable_thinking=False)
                completion=json.dumps(r["label"],ensure_ascii=False,separators=(",",":"))+tok.eos_token
                rows.append({"prompt":prompt,"completion":completion})
        return Dataset.from_list(rows)
    train_ds=data(args.train,args.oversample_non_calculate)
    val_ds=data(args.val)  # validação nunca é sobreamostrada
    print("Linhas de treino:",len(train_ds),"| fator non-calculate:",args.oversample_non_calculate)
    config={
        "output_dir":str(Path(args.output).parent/"train_logs"),
        "per_device_train_batch_size":1,
        "gradient_accumulation_steps":4,
        "max_steps":args.max_steps,
        "learning_rate":args.lr,
        "warmup_ratio":0.03,
        "logging_steps":10,
        "save_steps":args.save_steps,
        "eval_steps":args.save_steps,
        "eval_strategy":"steps",
        "save_strategy":"steps",
        "save_total_limit":2,
        "optim":"adamw_8bit",
        "lr_scheduler_type":"cosine",
        "fp16":use_fp16,
        "bf16":False,
        "seed":3407,
        "report_to":"none",
        "completion_only_loss":True,
        "dataset_num_proc":1,
        "gradient_checkpointing":True,
        "max_length":args.max_length,
    }
    # Cross-version resilience for TRL/Unsloth's SFTConfig naming.
    params=inspect.signature(SFTConfig).parameters
    if "max_length" not in params and "max_seq_length" in params:
        config["max_seq_length"]=config.pop("max_length")
    if "eval_strategy" not in params and "evaluation_strategy" in params:
        config["evaluation_strategy"]=config.pop("eval_strategy")
    config={k:v for k,v in config.items() if k in params}
    trainer_kwargs={"model":model,"train_dataset":train_ds,"eval_dataset":val_ds,"args":SFTConfig(**config)}
    trainer_params=inspect.signature(SFTTrainer.__init__).parameters
    trainer_kwargs["processing_class" if "processing_class" in trainer_params else "tokenizer"]=tok
    trainer=SFTTrainer(**trainer_kwargs)
    torch.cuda.reset_peak_memory_stats(0)
    result=trainer.train()
    Path(args.output).mkdir(parents=True,exist_ok=True)
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    if args.history_out:
        hist={"schema_version":"engmath_01b_train_history/1","model":args.model,"max_steps":args.max_steps,
              "max_length":args.max_length,"lr":args.lr,"weight_dtype":str(weight_dtype),"fp16_amp":use_fp16,
              "global_step":trainer.state.global_step,"train_metrics":result.metrics,
              "peak_vram_bytes_gpu0":int(torch.cuda.max_memory_allocated(0)),
              "train_rows":len(train_ds),"oversample_non_calculate":args.oversample_non_calculate,"val_rows":len(val_ds),"log_history":trainer.state.log_history}
        Path(args.history_out).parent.mkdir(parents=True,exist_ok=True)
        Path(args.history_out).write_text(json.dumps(hist,ensure_ascii=False,indent=2,default=str),encoding="utf-8")
    print("Adapter LoRA salvo em:",args.output)
    print("PRÓXIMO PASSO: execute predict_kaggle.py no split test e compare com o modelo base.")

if __name__=="__main__":main()
