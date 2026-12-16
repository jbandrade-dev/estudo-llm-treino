"""Synthetic, reproducible, *verified* training/evaluation suite.
Train and test use different surface templates; values/seed are distinct. The
holdout also includes unusual dimensions for generalization checking.
"""
import argparse
import json
import random
from pathlib import Path
from engmath.engine import REQUIRED, calculate_cabinet, ValidationError
from engmath.serialization import ENCODING, NEWLINE, SERIALIZATION, dumps_record, write_text_lf

SYSTEM = (
    "Você é o EngMath-Parser v1, especializado em engenharia moveleira. "
    "Responda APENAS um objeto JSON. "
    "Quando todos os parâmetros existem, devolva "
    '{"action":"calculate","tool":"cabinet_cutlist_v1","args":{...}}. '
    "Não calcule resultados numericamente no texto: o motor fará isso. "
    "Se faltar parâmetro obrigatório, devolva "
    '{"action":"ask_clarification","missing_fields":["campo"]}. '
    "Se houver impossibilidade geométrica expressa, devolva "
    '{"action":"reject","code":"GEOMETRY_INVALID"}. '
    "Não invente valores. Não modifique unidades. "
    "Parâmetros obrigatórios: " + ", ".join(REQUIRED) + ". "
    "assembly deve ser entre_laterais ou tampo_sobre_laterais. "
    "Preço em BRL por m² (chapa e fundo) e por metro (fita)."
)

# Field descriptions have the exact unit/semantic meaning. The unusual held-out
# templates are separate from the training templates, not shared variations.
TEMPLATES_TRAIN = [
    "Preciso da lista de corte de um armário. {fields}",
    "Monte o orçamento de material para a marcenaria seguindo PANEL_MDF_V1: {fields}",
    "Solicitação técnica do projetista: {fields}",
    "Especificação do módulo em milímetros e BRL: {fields}",
    "Confira se é possível fabricar o módulo e devolva a instrução de ferramenta: {fields}",
    "Pedido de gabinete modular: {fields}",
]
TEMPLATES_HOLDOUT = [
    "Quero relacionar painéis, fita de borda e custo estimado, sem fazer nesting. Informações: {fields}",
    "O projeto enviado pelo cliente exige as seguintes condições; transforme em operação validável: {fields}",
    "Ficha de produção do armário, cotas nominais e critérios construtivos: {fields}",
]

KEY_LABELS = {
    "width_mm": ["largura externa", "larg. total", "medida horizontal"],
    "height_mm": ["altura externa", "altura total", "medida vertical"],
    "depth_mm": ["profundidade do corpo", "profundidade de carcaça", "prof. nominal"],
    "panel_mm": ["espessura MDF/MDP", "painel principal", "espessura da chapa"],
    "assembly": ["montagem de tampo/base", "sistema de montagem", "configuração tampo/base"],
    "back_mm": ["espessura do fundo aplicado", "fundo traseiro", "chapa de fundo"],
    "dividers": ["divisórias verticais internas", "número de divisórias", "divisórias"],
    "shelves_per_bay": ["prateleiras por vão", "prateleiras por módulo", "prateleiras em cada nicho"],
    "doors": ["portas sobrepostas", "folhas de porta", "quantidade de portas"],
    "gap_mm": ["folga perimetral nominal", "revelação entre portas/bordas", "gap de portas"],
    "panel_cost_m2": ["preço chapa principal R$/m²", "custo do MDF R$/m²", "painel R$/m²"],
    "back_cost_m2": ["preço fundo R$/m²", "custo fundo R$/m²", "fundo R$/m²"],
    "edge_cost_m": ["preço fita R$/m", "custo fita R$/m", "borda R$/m"],
    "waste_pct": ["margem de perda %", "desperdício previsto %", "provisão de perda %"],
}

def sample_spec(rng:random.Random, heldout:bool=False) -> dict:
    factor = 1 if heldout else 10
    width = rng.randint(400//factor,2300//factor)*factor
    height = rng.randint(600//factor,2480//factor)*factor
    depth = rng.randint(300//factor,760//factor)*factor
    dividers = rng.choice([0,0,0,1,1,2,3])
    doors = rng.choice([0,0,1,2,2,3,4])
    # Need feasible leaves and opening dimensions. Retry sample quickly.
    for _ in range(400):
        width = rng.randint(400//factor,2300//factor)*factor
        dividers = rng.choice([0,0,1,1,2,3])
        doors = rng.choice([0,0,1,2,2,3,4])
        t = rng.choice([15,18,25])
        gap = rng.choice([2,3,4,5])
        opening = (width - (2+dividers)*t)/(dividers+1)
        leaf = (width - (doors+1)*gap)/doors if doors else 400
        if opening >= 220 and 180 <= leaf <= 650:
            break
    else:
        raise RuntimeError("failed to sample valid geometry")
    return {
        "width_mm": width,"height_mm":height,"depth_mm":depth,
        "panel_mm":t,
        "assembly":rng.choice(["entre_laterais","tampo_sobre_laterais"]),
        "back_mm":rng.choice([0,3,6]),
        "dividers":dividers,"shelves_per_bay":rng.randint(0,5),
        "doors":doors,"gap_mm":gap,
        "panel_cost_m2":rng.choice([75,85,100,110,130,150,180,220,260]),
        "back_cost_m2":rng.choice([35,45,60,80,100]),
        "edge_cost_m":rng.choice([2,3,4,5,7,9,12]),
        "waste_pct":rng.choice([0,5,8,10,12,15,20]),
    }

def render(spec:dict,rng:random.Random,heldout:bool) -> str:
    # Shuffled order, controlled label paraphrases. No gold answer in input.
    keys = list(spec)
    rng.shuffle(keys)
    fields=[]
    for k in keys:
        label=rng.choice(KEY_LABELS[k])
        value=spec[k]
        if k in ("width_mm","height_mm","depth_mm","panel_mm","back_mm","gap_mm"):
            val=f"{value} mm"
        elif k=="waste_pct":
            val=f"{value}%"
        elif k in ("panel_cost_m2","back_cost_m2"):
            val=f"R$ {value}/m²"
        elif k=="edge_cost_m":
            val=f"R$ {value}/m"
        else:
            val=str(value)
        fields.append(f"{label}: {val}")
    templates=TEMPLATES_HOLDOUT if heldout else TEMPLATES_TRAIN
    glue=rng.choice(["; "," | ",". "])
    return rng.choice(templates).format(fields=glue.join(fields))

def example(idx:int,rng:random.Random,heldout:bool) -> dict:
    # By construction all valid samples are checked by the deterministic oracle.
    s=sample_spec(rng, heldout)
    probability=rng.random()
    case="valid"
    if probability < 0.12:
        case="missing"
        omit=rng.choice(["panel_mm","assembly","gap_mm","width_mm","depth_mm","panel_cost_m2","back_mm"])
        s.pop(omit)
        label={"action":"ask_clarification","missing_fields":[omit]}
    elif probability < 0.22:
        case="invalid"
        bad_key,bad_val=rng.choice([
            ("width_mm", 200), ("height_mm", 300), ("depth_mm", 100),
            ("panel_mm", 40), ("gap_mm", 20), ("waste_pct", 70),
            ("doors", 9), ("dividers", 8),
        ])
        s[bad_key]=bad_val
        label={"action":"reject","code":"GEOMETRY_INVALID"}
    else:
        label={"action":"calculate","tool":"cabinet_cutlist_v1","args":s}
        try:
            calculate_cabinet(s)
        except ValidationError as ex:
            raise AssertionError(f"Generator produced invalid spec: {s}: {ex}") from ex
    text=render(s,rng,heldout)
    return {"id":f"ex_{idx:06d}","case":case,"prompt":text,"label":label,
            "policy_version":"PANEL_MDF_V1"}

def generate(base:Path,train_n:int=4500,val_n:int=500,test_n:int=1200,stress_n:int=300,seed:int=3407):
    base.mkdir(parents=True,exist_ok=True)
    offsets={"train":0,"val":100000,"test":200000,"stress":300000}
    counts={"train":train_n,"val":val_n,"test":test_n,"stress":stress_n}
    for split,n in counts.items():
        rng=random.Random(seed+offsets[split]); heldout=split in ("test","stress")
        # newline=NEWLINE: LF em qualquer SO (#41); sem isso o Windows grava CRLF.
        with (base/f"{split}.jsonl").open("w",encoding=ENCODING,newline=NEWLINE) as f:
            for i in range(n):
                ex=example(offsets[split]+i,rng,heldout)
                if split == "stress" and ex["case"]=="valid":
                    # Heldout prompts only; stress evaluation is baseline for OOD templates.
                    ex["challenge"]="unseen_template_and_unusual_dimensions"
                f.write(dumps_record(ex)+NEWLINE)
        print(f"Generated {split}: {n}")
    write_text_lf(base/"manifest.json",json.dumps({"generator_seed":seed,"counts":counts,
        "policy":"PANEL_MDF_V1","template_split":"train!=test/stress",
        "serialization":SERIALIZATION},ensure_ascii=False,indent=2)+NEWLINE)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--out",default="data");a.add_argument("--train",type=int,default=4500)
    a.add_argument("--val",type=int,default=500);a.add_argument("--test",type=int,default=1200)
    a.add_argument("--stress",type=int,default=300); a.add_argument("--seed",type=int,default=3407)
    v=a.parse_args();generate(Path(v.out),v.train,v.val,v.test,v.stress,v.seed)
