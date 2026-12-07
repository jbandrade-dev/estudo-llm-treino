"""Kaggle T4 text-only supervised fine-tuning (LoRA FP16, no QLoRA).
Requires a current Unsloth/Transformers v5/TRL installation. No external
training is executed by the project author; run this in your Kaggle session.
"""
import argparse,inspect,json,os
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM","false")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--train",default="data/train.jsonl")
    p.add_argument("--val",default="data/val.jsonl")
    p.add_argument("--model",default="unsloth/Qwen3.5-2B")
    p.add_argument("--output",default="/kaggle/working/engmath_adapter")
    p.add_argument("--max-steps",type=int,default=600)
    p.add_argument("--max-length",type=int,default=1536)
    p.add_argument("--lr",type=float,default=0.0001)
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
    def data(path):
        rows=[]
        with open(path,encoding="utf-8") as f:
            for line in f:
                r=json.loads(line)
                msgs=[{"role":"system","content":SYSTEM},{"role":"user","content":r["prompt"]}]
                prompt=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True,enable_thinking=False)
                completion=json.dumps(r["label"],ensure_ascii=False,separators=(",",":"))+tok.eos_token
                rows.append({"prompt":prompt,"completion":completion})
        return Dataset.from_list(rows)
    train_ds=data(args.train)
    val_ds=data(args.val)
    config={
        "output_dir":str(Path(args.output).parent/"train_logs"),
        "per_device_train_batch_size":1,
        "gradient_accumulation_steps":4,
        "max_steps":args.max_steps,
        "learning_rate":args.lr,
        "warmup_ratio":0.03,
        "logging_steps":20,
        "save_steps":200,
        "eval_steps":200,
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
    trainer.train()
    Path(args.output).mkdir(parents=True,exist_ok=True)
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    print("Adapter LoRA salvo em:",args.output)
    print("PRÓXIMO PASSO: execute predict_kaggle.py no split test e compare com o modelo base.")

if __name__=="__main__":main()
