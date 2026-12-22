"""Five families sequentially: r4.2, no balancing, three S1/two fixed-S3 seeds."""
import argparse
import contextlib
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo
from src.config import ROOT, load, write_json
from src.run_one import resolved, run_id

REPORT=ROOT/'reports/sequential_r42'


def experiments():
    scope=load('configs/sequential_r42.yaml')
    controls={k:v for k,v in scope.items() if k not in ['dataset','protocol_seeds','model_overrides','imbalance']}
    controls.update(datasets=['r4.2'],seeds=[11,22,33],ablation='core',
                    split_design='S3 frozen fit/validation/test/random-calibration/temporal-calibration at split seed 11',
                    split_manifest_sha256=split_digest())
    for model in scope['models']:
        for protocol,seeds in scope['protocol_seeds'].items():
            for seed in seeds:
                yield resolved('r4.2',protocol,model,'none',seed,
                               overrides=dict(controls,model_params=scope['model_overrides'][model]))


def prepare_splits():
    scope=load('configs/sequential_r42.yaml')
    original=ROOT/'splits/r4.2';dest=ROOT/scope['split_root']/'r4.2'
    dest.mkdir(parents=True,exist_ok=True)
    for protocol,seeds in scope['protocol_seeds'].items():
        available=json.loads((original/f'{protocol}.json').read_text())
        entries=[]
        for seed in seeds:
            source_seed=11 if protocol=='S3' else seed
            entry=dict(next(e for e in available if e['seed']==source_seed and e['fold']==0))
            entry.update(seed=seed,split_seed=source_seed)
            for key in ['indices_file','unit_ids_file']:
                source=original/entry[key];target=dest/entry[key]
                if not target.exists():os.link(source,target)
            entries.append(entry)
        write_json(dest/f'{protocol}.json',entries)


def split_digest():
    directory=ROOT/load('configs/sequential_r42.yaml')['split_root']/'r4.2'
    if not directory.exists():return None
    h=hashlib.sha256()
    files=set()
    for protocol in ['S1','S3']:
        manifest=directory/f'{protocol}.json';files.add(manifest)
        for e in json.loads(manifest.read_text()):
            files.update(directory/e[k] for k in ['indices_file','unit_ids_file'])
    for path in sorted(files):
        h.update(path.name.encode());h.update(path.read_bytes())
    return h.hexdigest()


class SplitRoot:
    def __init__(self,directory):self.directory=directory
    def __truediv__(self,name):return self.directory if name=='splits' else ROOT/name
    def __fspath__(self):return os.fspath(ROOT)


@contextlib.contextmanager
def split_runtime(config):
    import src.run_one as runner
    before=runner.ROOT;runner.ROOT=SplitRoot(ROOT/config['split_root'])
    try:yield
    finally:runner.ROOT=before


def state(configs,current,error=None):
    models=load('configs/sequential_r42.yaml')['models']
    counts={model:sum((ROOT/c['results']/'r4.2/runs'/run_id(c)/'DONE').exists()
                     for c in configs if c['model']==model) for model in models}
    status=dict(updated=datetime.now(ZoneInfo('Asia/Calcutta')).isoformat(),completed=sum(counts.values()),
                expected=len(configs),complete=sum(counts.values())==len(configs),models=counts,
                current=current,error=error,imbalance='none',protocol_seeds={'S1':[11,22,33],'S3':[11,22]})
    write_json(REPORT/'status.json',status)
    (ROOT/'STATE.md').write_text('# STATE\n\nActive scope: all five families sequentially on r4.2, no balancing.\n'
        'S1: seeds 11/22/33. S3: seeds 11/22 with identical fit/validation/calibration/test rows.\n'
        'Original studies remain separate. Scope supersedes earlier wait-for-next-model instructions.\n\n'
        f'Updated: {status["updated"]}\nCompleted: {status["completed"]}/{len(configs)}\n'
        f'Model counts: {counts}\nCurrent: {current}\nError: {error}\n\n'
        'Resume: `myenv/Scripts/python.exe -m src.bootstrap -m src.sequential_r42`\n'
        'Reports: reports/sequential_r42. Logs: logs/sequential_r42.stdout.log and logs/sequential_r42/runs.\n',encoding='utf-8')
    return status


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-config');p.add_argument('--report-only',action='store_true');args=p.parse_args()
    if args.run_config:
        c=json.loads((ROOT/args.run_config).read_text())
        from src.run_one import execute
        with split_runtime(c):execute(c)
        return
    from filelock import FileLock
    (ROOT/'logs').mkdir(exist_ok=True)
    with FileLock(str(ROOT/'logs/sequential_r42.lock'),timeout=0):
        prepare_splits();configs=list(experiments());REPORT.mkdir(parents=True,exist_ok=True)
        write_json(REPORT/'manifest.json',[dict(run_id=run_id(c),config=c) for c in configs])
        state(configs,'Preparing requested sequential study')
        if not args.report_only:
            import torch
            if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; no silent fallback')
            print('GPU',torch.cuda.get_device_name(0),'runs',len(configs),flush=True)
            for number,c in enumerate(configs,1):
                rid=run_id(c);out=ROOT/c['results']/'r4.2/runs'/rid
                if (out/'DONE').exists():continue
                title=f'{number}/{len(configs)} {c["model"]}/{c["protocol"]}/seed{c["seed"]}'
                state(configs,title);print('START',title,rid,flush=True)
                path=ROOT/'configs/sequential_r42_runs'/f'{rid}.json';write_json(path,c)
                logs=ROOT/'logs/sequential_r42/runs';logs.mkdir(parents=True,exist_ok=True)
                env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
                start=time.perf_counter()
                with (logs/f'{rid}.log').open('a',encoding='utf-8') as log:
                    command=[sys.executable,'-u','-m','src.bootstrap','-m','src.sequential_r42','--run-config',str(path.relative_to(ROOT))]
                    result=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                if result.returncode:
                    state(configs,title,f'exit {result.returncode}; inspect {logs/(rid+".log")}')
                    raise RuntimeError(f'{title} failed: {result.returncode}')
                print('DONE',rid,'seconds',round(time.perf_counter()-start,1),flush=True)
                from src.sequential_r42_report import report
                report(configs)
                state(configs,f'Completed {title}; next family starts only after its predecessor finishes all five runs')
        from src.sequential_r42_report import report
        report(configs,figures=True)
        state(configs,'Sequential study complete' if all((ROOT/c['results']/'r4.2/runs'/run_id(c)/'DONE').exists() for c in configs)
              else 'Partial reports refreshed')


if __name__=='__main__':main()
