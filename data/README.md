# Dataset sintético — EngMath-01

O repositório não versiona os quatro arquivos JSONL gerados. Gere localmente:

```bash
python -m engmath.generate --out data --seed 3407
python scripts/audit_dataset.py --out docs/data_audit_local.json
```

Splits padrão: train=4500, val=500, test=1200, stress=300. Política PANEL_MDF_V1. Os exemplos sintéticos precisam de revisão especializada antes de uso comercial.