#!/usr/bin/env python3
"""Non-forgiving audit of Kaggle outputs. No synthetic results are supplied."""
import hashlib
import json
from pathlib import Path
import sys


def inspect(root):
    root=Path(root)
    # Some CLI versions preserve 'output/' prefix, others flatten files.
    states=list(root.rglob('run_status.json'))
    scan=states[0].parent if len(states)==1 else root
    required=['run_status.json', 'baseline_metrics.json', 'tuned_metrics.json', 'evidence.json', 'adapter.tar.gz']
    files={name:scan/name for name in required}
    missing=[x for x,p in files.items() if not p.exists()]
    result={'dir':str(scan),'missing':missing, 'status':'INCOMPLETE', 'sha256':{}}
    if files['run_status.json'].exists():
        run=json.loads(files['run_status.json'].read_text(encoding='utf-8'))
        result['remote_run_status']=run
        status=run.get('status','UNKNOWN')
        if status=='SMOKE_ONLY' and not missing:
            result['status']='SMOKE_ONLY'
        elif status=='SMOKE_ONLY':
            result['status']='INCOMPLETE_SMOKE'
        elif not missing and status in {'TRAINED_GGUF_PENDING','COMPLETED_WITH_EXPORT'}:
            result['status']='TRAINED_VERIFIED_OUTPUTS'
        if status=='COMPLETED_WITH_EXPORT' and not list(scan.rglob('*.gguf')):
            result['status']='INCOMPLETE_MISSING_GGUF'
    for f in scan.rglob('*'):
        if f.is_file():
            if f.stat().st_size > 0 and f.suffix.lower() in {'.json', '.gz', '.gguf'}:
                h=hashlib.sha256()
                with f.open('rb') as infile:
                    for chunk in iter(lambda:infile.read(1024*1024),b''):
                        h.update(chunk)
                result['sha256'][str(f.relative_to(scan))]=h.hexdigest()
    for label in ('baseline','tuned'):
        path=scan/f'{label}_metrics.json'
        if path.exists():
            try:
                result[f'{label}_rates']=json.loads(path.read_text(encoding='utf-8')).get('rates_pct')
            except (OSError,ValueError):
                result['status']='INCOMPLETE_BAD_METRICS'
    return result

if __name__=='__main__':
    if len(sys.argv)!=2:
        raise SystemExit('Uso: python scripts/verify_artifacts.py <diretorio_download>')
    v=inspect(sys.argv[1]); print(json.dumps(v,indent=2,ensure_ascii=False))
    raise SystemExit(0 if v['status'] in {'TRAINED_VERIFIED_OUTPUTS','SMOKE_ONLY'} else 2)
