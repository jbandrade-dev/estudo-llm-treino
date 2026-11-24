#!/usr/bin/env python3
"""Audit generated engineering dataset before Kaggle training (stdlib only)."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from engmath.engine import calculate_cabinet, ValidationError


def audit(path):
    root=Path(path)
    reports={}
    all_ids=set(); train_prompts=set(); test_prompts=set()
    flags=[]
    for name in ('train','val','test','stress'):
        fn=root/f'{name}.jsonl'
        rows=[json.loads(v) for v in fn.read_text(encoding='utf-8').splitlines() if v.strip()]
        ids=[r['id'] for r in rows]
        if len(ids)!=len(set(ids)):
            flags.append(f'{name}: duplicate IDs')
        if all_ids.intersection(ids):
            flags.append(f'{name}: ID collision across splits')
        all_ids.update(ids)
        actions=Counter(r['label']['action'] for r in rows)
        prompts=[r['prompt'] for r in rows]
        if len(prompts)!=len(set(prompts)):
            flags.append(f'{name}: repeated prompt within split')
        (train_prompts if name in ('train','val') else test_prompts).update(prompts)
        errors=0
        for row in rows:
            label=row['label']
            if label['action']=='calculate':
                try:calculate_cabinet(label['args'])
                except (ValidationError,TypeError,ValueError,KeyError):errors+=1
        if errors:
            flags.append(f'{name}: invalid calculate gold={errors}')
        reports[name]={'n':len(rows),'actions':dict(actions), 'invalid_calculate_labels':errors,
                       'sha256':hashlib.sha256(fn.read_bytes()).hexdigest()}
    if train_prompts.intersection(test_prompts):
        flags.append('Exact identical prompt across train/val and test/stress')
    return {'status':'PASS' if not flags else 'FAIL','flags':flags,'splits':reports,
            'note':'Somente audita problemas estruturais; não prova qualidade semântica ou ausência de near-duplicates.'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',default=str(ROOT/'data'));p.add_argument('--out')
    a=p.parse_args();r=audit(a.data);s=json.dumps(r,ensure_ascii=False,indent=2)
    if a.out:Path(a.out).write_text(s,encoding='utf-8')
    print(s)
    raise SystemExit(0 if r['status']=='PASS' else 2)
