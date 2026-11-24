"""Export a trained Qwen3.5 adapter to a quantized GGUF for VPS/Android.
Requires extra disk space and a recent Unsloth + llama.cpp conversion backend.
"""
import argparse

def main():
    p=argparse.ArgumentParser();p.add_argument("--adapter",default="/kaggle/working/engmath_adapter")
    p.add_argument("--out",default="/kaggle/working/engmath_2b_q4")
    a=p.parse_args()
    import torch
    from unsloth import FastLanguageModel
    model,tok=FastLanguageModel.from_pretrained(model_name=a.adapter,max_seq_length=2048,load_in_16bit=True,load_in_4bit=False,dtype=torch.float16)
    model.save_pretrained_gguf(a.out,tok,quantization_method="q4_k_m")
    print("GGUF pronto em",a.out,"(se o conversor instalado suportar Qwen3.5).")
if __name__=="__main__":main()
