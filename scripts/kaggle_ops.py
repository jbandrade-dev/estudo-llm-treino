#!/usr/bin/env python3
"""EngMath-01: safe Kaggle CLI staging and basic workflow automation.

No credentials are handled or stored by this script. `prepare` is offline.
Network operations call the official `kaggle` executable with subprocess argv.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / 'kaggle_job'
SOURCE_NB = ROOT / 'notebooks' / 'engmath_agent_api.ipynb'
SKIP_DIRS = {'kaggle_job', '.git', '.venv', 'venv', '__pycache__', 'results', 'checkpoints', '.pytest_cache'}
SKIP_NAMES = {'kaggle.json', '.env', '.env.local', 'access_token', 'id_rsa', 'id_ed25519'}
SLUG = re.compile(r'^[a-z0-9][a-z0-9-]{2,49}$')


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def source_files(root: Path = ROOT):
    for p in sorted(root.rglob('*')):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts) or p.name in SKIP_NAMES:
            continue
        if p.suffix in {'.gguf', '.safetensors', '.pt', '.ckpt'}:
            continue
        if p.name.startswith('.env') or p.suffix in {'.pem', '.key', '.p12', '.pfx'} or p.name.lower() in {'credentials.json', 'secrets.json'}:
            continue
        if p.name.endswith('.zip') or p.name.endswith('.tar.gz'):
            continue
        yield p, rel


def prepare_files(user: str, dataset_slug='engmath-01-agent-input', kernel_slug='engmath-01-sol62', stage: Path = STAGE):
    if not SLUG.fullmatch(user) or not SLUG.fullmatch(dataset_slug) or not SLUG.fullmatch(kernel_slug):
        raise ValueError('User/slug inválido: apenas minúsculas, números e hífens (3 a 50 chars).')
    if not SOURCE_NB.exists():
        raise FileNotFoundError(SOURCE_NB)
    dataset_ref, kernel_ref = f'{user}/{dataset_slug}', f'{user}/{kernel_slug}'
    dataset_dir, kernel_dir = stage / 'dataset', stage / 'kernel'
    dataset_dir.mkdir(parents=True, exist_ok=True)
    kernel_dir.mkdir(parents=True, exist_ok=True)
    archive = dataset_dir / 'engmath_01.zip'
    with ZipFile(archive, 'w', ZIP_DEFLATED, compresslevel=7) as z:
        for p, rel in source_files():
            z.write(p, Path('engmath_01') / rel)
    dataset_meta = {
        'title': 'EngMath 01 Agent Input',
        'id': dataset_ref,
        'licenses': [{'name': 'CC-BY-NC-SA-4.0'}],
        'description': "Private synthetic technical engineering LLM training lab. Do not publish without owner's consent.",
    }
    kernel_meta = {
        'id': kernel_ref,
        'title': 'EngMath 01 Sol62',
        'code_file': 'engmath_agent_api.ipynb',
        'language': 'python',
        'kernel_type': 'notebook',
        'is_private': True,
        'enable_gpu': True,
        'enable_internet': True,
        'machine_shape': 'NvidiaTeslaT4',
        'dataset_sources': [dataset_ref],
        'competition_sources': [],
        'kernel_sources': [],
        'model_sources': [],
    }
    (dataset_dir / 'dataset-metadata.json').write_text(json.dumps(dataset_meta, indent=2), encoding='utf-8')
    (kernel_dir / 'kernel-metadata.json').write_text(json.dumps(kernel_meta, indent=2), encoding='utf-8')
    shutil.copy2(SOURCE_NB, kernel_dir / 'engmath_agent_api.ipynb')
    prepared = {
        'prepared_at_utc': datetime.now(timezone.utc).isoformat(),
        'dataset_ref': dataset_ref,
        'kernel_ref': kernel_ref,
        'archive_sha256': sha256(archive),
        'notebook_sha256': sha256(kernel_dir / 'engmath_agent_api.ipynb'),
        'input_archive': str(archive),
        'privacy': 'private',
        'notes': 'Preparing files is offline; it does NOT run Kaggle or train the model.',
    }
    (stage / 'prepared.json').write_text(json.dumps(prepared, indent=2), encoding='utf-8')
    return prepared


def prepared(stage=STAGE):
    p = stage / 'prepared.json'
    if not p.exists():
        raise FileNotFoundError('Execute prepare --user <SEU_HANDLE_KAGGLE> primeiro.')
    obj = json.loads(p.read_text(encoding='utf-8'))
    return obj


IDS_FILES = {'smoke': 'reports/01A/ids_test10.json', 'train': 'reports/01A/ids_test100.json'}
AUTHORIZATION_FILES = {'smoke': 'reports/01A/authorization_smoke.json', 'train': 'reports/01B/authorization_train_r2.json'}


def gpu_gate(cfg: dict, quota_seconds: float) -> dict:
    """Portão da #8 antes de qualquer push: pedido compute_job/1 derivado da config real + autorização registrada.

    Só PASS libera o push. REFUSED/BLOCKED levantam ValueError com os códigos; nada é ajustado para caber."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / 'scripts'))
    from harness.compute import adapters, budget, preflight
    from harness.schemas.validate import load_json_strict
    from smoke_01a import make_job
    job = make_job('kaggle', cfg['mode'], cfg['steps'], cfg['seconds'], cfg['max_length'])
    auth, errors = budget.extract_authorization(load_json_strict(str(ROOT / cfg['authorization'])))
    if errors:
        raise ValueError('Autorização inválida: %s' % [e['code'] for e in errors])
    report = preflight.run_preflight(job, auth, adapters.make_adapter('kaggle', quota_remaining_seconds=quota_seconds))
    report = json.loads(json.dumps(report, default=str))
    report['job'] = job
    if report['status'] != 'PASS':
        raise ValueError('Preflight %s: %s' % (report['status'], [(e['code'], e.get('field')) for e in report['errors']]))
    return report


def build_run_config(mode: str, steps: int | None, max_length: int | None,
                     seconds: int = 1800, authorization: str | None = None) -> dict:
    """Config do kernel (pura, sem I/O de staging). `seconds` é o mesmo valor do --timeout do push."""
    if mode not in ('smoke', 'train'):
        raise ValueError('Use modo smoke ou train.')
    ids_doc = json.loads((ROOT / IDS_FILES[mode]).read_text(encoding='utf-8'))
    cfg = {
        'mode': mode,
        # 01B rodada 2: 1125 passos (= 4500 linhas, o tamanho do train original) com reforço non-calculate x2.
        'steps': steps if steps is not None else (20 if mode == 'smoke' else 1125),
        'oversample_non_calculate': 1 if mode == 'smoke' else 2,
        'baseline_n': ids_doc['n'],
        'test_n': ids_doc['n'],
        'ids_file': IDS_FILES[mode],
        'seconds': seconds,
        'authorization': authorization or AUTHORIZATION_FILES[mode],
        # 01B (#10): stress completo (300) e tuned no test completo (1200, denominador do gate da #25).
        'stress_n': 0 if mode == 'smoke' else 300,
        'test_full_n': 0 if mode == 'smoke' else 1200,
        # Lotes só de prompts com o mesmo comprimento (predict_kaggle.py); o smoke fica em 1, como na #9.
        'batch_size': 1 if mode == 'smoke' else 8,
        # 1024: o maior exemplo de train/val tem 535 tokens (truncation_guard do smoke v3); a guarda roda de novo no kernel.
        'max_length': max_length if max_length is not None else 1024,
        'export_gguf': mode == 'train',
    }
    if cfg['steps'] < 1 or cfg['steps'] > 10000 or cfg['max_length'] < 256 or cfg['max_length'] > 8192:
        raise ValueError('Limites de steps/max_length fora da política')
    if not isinstance(seconds, int) or seconds < 60 or seconds > 43200:
        raise ValueError('Timeout fora do intervalo de segurança [60,43200].')
    return cfg


def write_staged_notebook(cfg: dict, stage: Path = STAGE) -> str:
    target=stage/'kernel'/'engmath_agent_api.ipynb'
    notebook=json.loads(target.read_text(encoding='utf-8'))
    matches=[c for c in notebook['cells'] if 'engmath-run-config' in c.get('metadata',{}).get('tags',[])]
    if len(matches)!=1:
        raise ValueError('Tag de configuração do notebook ausente/duplicada')
    matches[0]['source']=[
        '# EngMath-01 config gerada por scripts/kaggle_ops.py\n',
        'RUN = '+repr(cfg)+'\n',
        'assert RUN["mode"] in ("smoke", "train")\n',
        'print("EngMath API run:", RUN)\n',
        'assert RUN["baseline_n"] == RUN["test_n"], "baseline/tuned exigem mesmo n"\n',
    ]
    target.write_text(json.dumps(notebook,ensure_ascii=False,indent=2),encoding='utf-8')
    return sha256(target)


def configure_staged_notebook(mode: str, steps: int | None, max_length: int | None,
                              seconds: int = 1800, authorization: str | None = None, stage: Path = STAGE) -> dict:
    cfg = build_run_config(mode, steps, max_length, seconds, authorization)
    digest = write_staged_notebook(cfg, stage)
    metadata=prepared(stage)
    metadata['last_requested_run']={'config':cfg,'notebook_sha256':digest,'prepared_at_utc':datetime.now(timezone.utc).isoformat()}
    (stage/'prepared.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    return cfg


def push_kernel(mode, steps, max_length, timeout, authorization, quota_seconds, stage: Path = STAGE, runner=None):
    """Portão da #8 ANTES de gravar o notebook; o --timeout enviado é o mesmo `seconds` validado pelo portão."""
    runner = runner or kaggle_command
    if timeout is None:
        timeout = 1800 if mode == 'smoke' else 21600
    # A autorização viaja no ZIP do dataset: precisa estar dentro do repositório (versionada).
    auth_rel = Path(authorization).resolve().relative_to(ROOT).as_posix()
    cfg = build_run_config(mode, steps, max_length, timeout, auth_rel)
    print('CONFIG DE SUBMISSÃO:', cfg)
    gate = gpu_gate(cfg, quota_seconds)
    if gate['job']['seconds'] != cfg['seconds']:
        raise ValueError('Portão validou tempo diferente do enviado')
    digest = write_staged_notebook(cfg, stage)
    meta = prepared(stage)
    meta['last_requested_run'] = {'config': cfg, 'notebook_sha256': digest, 'preflight': gate,
                                  'prepared_at_utc': datetime.now(timezone.utc).isoformat()}
    (stage/'prepared.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    print('PREFLIGHT #8:', gate['status'], 'credencial:', gate['facts'].get('credential_source'))
    runner(['kernels', 'push', '-p', str(stage / 'kernel'),
            '--timeout', str(cfg['seconds']), '--accelerator', 'NvidiaTeslaT4'])
    return cfg, gate


def kaggle_command(argv):
    if not shutil.which('kaggle'):
        raise RuntimeError('Kaggle CLI não encontrado. Instale: python -m pip install --upgrade kaggle')
    print('KAGGLE COMMAND:', ' '.join(['kaggle', *argv]), flush=True)
    subprocess.run(['kaggle', *argv], check=True)


def selftest():
    if sys.version_info < (3, 11):
        raise RuntimeError('Python 3.11+ necessário para o Kaggle CLI atual')
    subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'], check=True, cwd=ROOT)
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        o = prepare_files('engmath-agent-test', stage=Path(tmp))
        z = Path(tmp) / 'dataset' / 'engmath_01.zip'
        with ZipFile(z) as a:
            names = a.namelist()
            assert 'engmath_01/README.md' in names
            assert 'engmath_01/AGENTS.md' in names
            assert not any('kaggle.json' in n or '.env' in n for n in names)
        meta = json.loads((Path(tmp) / 'kernel' / 'kernel-metadata.json').read_text())
        assert meta['is_private'] is True and meta['machine_shape'] == 'NvidiaTeslaT4'
        assert o['archive_sha256'] == sha256(z)
    print('SELFTEST OK: testes + metadata + ZIP privado (sem requisições remotas).')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest='cmd', required=True)
    sub = subs.add_parser('prepare', help='preparar offline staging Kaggle')
    sub.add_argument('--user', required=True)
    sub.add_argument('--dataset-slug', default='engmath-01-agent-input')
    sub.add_argument('--kernel-slug', default='engmath-01-sol62')
    subs.add_parser('selftest', help='testar sem credenciais/API')
    subs.add_parser('upload-dataset', help='publicar dataset PRIVADO via Kaggle CLI')
    push = subs.add_parser('push', help='publicar/EXECUTAR kernel no Kaggle (exige preflight PASS da #8)')
    push.add_argument('--timeout', type=int, help='segundos; default 1800 smoke / 21600 train')
    push.add_argument('--authorization', required=True, help='bloco authorization (ex.: reports/01A/authorization_smoke.json)')
    push.add_argument('--quota-seconds', type=float, required=True, help='quota GPU restante, lida de `kaggle quota`')
    push.add_argument('--mode', choices=('smoke','train'), required=True, help='smoke pré-voo ou train real')
    push.add_argument('--steps', type=int, help='default: 20 smoke / 1125 train')
    push.add_argument('--max-length', type=int, help='default: 1024 (smoke e train)')
    subs.add_parser('status', help='consultar o kernel')
    subs.add_parser('logs', help='exibir logs do kernel')
    subs.add_parser('download', help='baixar output em pasta exclusiva')
    args = p.parse_args()
    if args.cmd == 'prepare':
        print(json.dumps(prepare_files(args.user, args.dataset_slug, args.kernel_slug), indent=2))
    elif args.cmd == 'selftest':
        selftest()
    else:
        data = prepared()
        if args.cmd == 'upload-dataset':
            kaggle_command(['datasets', 'create', '-p', str(STAGE / 'dataset')])
            print('Dataset enviado. Verifique:', data['dataset_ref'], 'com `kaggle datasets status`.')
        elif args.cmd == 'push':
            push_kernel(args.mode, args.steps, args.max_length, args.timeout, args.authorization, args.quota_seconds)
            print('Push realizado. CONFIRME execução em:', data['kernel_ref'])
        elif args.cmd == 'status':
            kaggle_command(['kernels', 'status', data['kernel_ref']])
        elif args.cmd == 'logs':
            kaggle_command(['kernels', 'logs', data['kernel_ref']])
        elif args.cmd == 'download':
            out = STAGE / 'downloads' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
            out.mkdir(parents=True, exist_ok=False)
            kaggle_command(['kernels', 'output', data['kernel_ref'], '-p', str(out)])
            print('Output baixado para', out)
            print('Valide: python scripts/verify_artifacts.py', out)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, RuntimeError, FileNotFoundError, subprocess.CalledProcessError) as ex:
        print('ERRO:', ex, file=sys.stderr)
        raise SystemExit(1)
