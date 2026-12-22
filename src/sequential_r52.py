"""r5.2 replication of the 25 saved r4.2 runs; shared scientific code is unchanged."""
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
from src.run_one import run_id, resolved

DATASET='r5.2'
REPORT=ROOT/'reports/sequential_r52'
RESULTS='results/sequential_r52'
SPLITS='splits/sequential_r52'
REFERENCE=ROOT/'reports/sequential_r42/manifest.json'
ALLOWED_DIFFERENCES={'dataset','datasets','results','split_root','study','dataset_fingerprint','split_manifest_sha256'}


def reference():
    records=json.loads(REFERENCE.read_text())
    assert len(records)==25
    for e in records:
        c=e['config'];assert c['dataset']=='r4.2' and c['imbalance']=='none'
        assert (ROOT/c['results']/'r4.2/runs'/e['run_id']/'DONE').exists()
        now=resolved('r4.2',c['protocol'],c['model'],'none',c['seed'])
        if c['implementation_hash']!=now['implementation_hash']:
            raise RuntimeError(f'Shared training/preprocessing source changed since r4.2: {c["model"]}')
    return records


def freeze_features():
    import joblib
    records=reference();features=None
    for e in records:
        c=e['config'];p=ROOT/c['results']/'r4.2/runs'/e['run_id']/'preprocessing.joblib'
        names=joblib.load(p)['features']
        if features is None:features=list(names)
        assert list(names)==features,'r4.2 runs did not use the same input feature schema'
    write_json(REPORT/'feature_schema.json',dict(features=features,count=len(features),
        sha256=hashlib.sha256(json.dumps(features).encode()).hexdigest(),source='all 25 fitted r4.2 preprocessors'))
    sources=['src/prepare.py','src/web_features.py','src/peer_features.py','src/validate.py',
             'src/make_splits.py','src/shared.py','Code/Common/common.py','src/run_one.py']
    sources += [f'src/models/{m}.py' for m in ['rf','xgb','lstm','gru','lstm_rf','recurrent']]
    write_json(REPORT/'shared_source_hashes.json',{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources})


def status(stage,current,configs=None,error=None):
    counts={m:0 for m in ['xgb','rf','lstm','gru','lstm_rf']}
    if configs:
        for c in configs:
            if (ROOT/RESULTS/DATASET/'runs'/run_id(c)/'DONE').exists():counts[c['model']]+=1
    s=dict(dataset=DATASET,updated=datetime.now(ZoneInfo('Asia/Calcutta')).isoformat(),stage=stage,
           current=current,completed=sum(counts.values()),expected=25,models=counts,
           complete=sum(counts.values())==25 and stage=='complete',error=error,
           reference='25 completed r4.2 runs',imbalance='none',protocol_seeds={'S1':[11,22,33],'S3':[11,22]})
    write_json(REPORT/'status.json',s)
    (ROOT/'STATE.md').write_text('# STATE\n\nActive scope: replicate the completed 25 r4.2 runs on r5.2.\n'
        'Only the dataset changes. Shared preparation/training code and all scientific settings are preserved.\n'
        'Same ordered model features; S1 seeds 11/22/33; S3 model seeds 11/22 with split seed 11 fixed.\n\n'
        f'Updated: {s["updated"]}\nStage: {stage}\nCurrent: {current}\n'
        f'Completed: {s["completed"]}/25\nModels: {counts}\nError: {error}\n\n'
        'Resume: `myenv/Scripts/python.exe -m src.bootstrap -m src.sequential_r52`\n'
        'Live reports: reports/sequential_r52. Logs: logs/sequential_r52.stdout.log and logs/sequential_r52/.\n'
        'r4.2 results are preserved under reports/sequential_r42 and results/sequential_r42.\n',encoding='utf-8')


def validate_reference_schema(version,cfg,validator):
    """Use the original validator on exactly the reference model inputs.

    Keep the full prepared table intact. Dataset-only columns are outside the
    replicated experiment, including attachment bytes absent from r4.2.
    """
    import pyarrow.parquet as pq
    source=ROOT/cfg['processed']/version
    groups=json.loads((source/'feature_groups.json').read_text())
    reference_features=json.loads((REPORT/'feature_schema.json').read_text())['features']
    # HTTP-derived columns are added by the following, unchanged web stage.
    selected=[f for f in reference_features if f in groups]
    names=pq.ParquetFile(source/'user_day_features.parquet').schema_arrow.names
    metadata=[c for c in ['unit_id','user','date','label','scenario_id','insider_user_id','insider_flag'] if c in names]
    projected_cfg=dict(cfg,processed='data/validation/sequential_r52')
    dest=ROOT/projected_cfg['processed']/version;dest.mkdir(parents=True,exist_ok=True)
    table=pq.read_table(source/'user_day_features.parquet',columns=metadata+selected)
    pq.write_table(table,dest/'user_day_features.parquet',compression='zstd')
    write_json(dest/'feature_groups.json',{f:groups[f] for f in selected})
    validator(version,projected_cfg)
    outcome=json.loads((dest/'validation.json').read_text())
    outcome.update(scope='exact r4.2 reference model-input schema',features_checked=len(selected),
                   excluded_dataset_only_columns=sorted(set(groups)-set(selected)),
                   feature_values_modified=False,validator_source_modified=False,tolerances_modified=False)
    write_json(source/'validation.json',outcome)
    print(f'Original validator passed on {len(selected)} reference input features; unused dataset-only columns excluded.',flush=True)


def prepare_stage(stage):
    expected=json.loads((REPORT/'shared_source_hashes.json').read_text())
    for path,sha in expected.items():
        if hashlib.sha256((ROOT/path).read_bytes()).hexdigest()!=sha:
            raise RuntimeError(f'Shared source changed during replication: {path}')
    cfg=load()
    if stage=='prepare':
        from src.prepare import prepare
        import src.validate as validation
        original=validation.validate
        validation.validate=lambda version,config:validate_reference_schema(version,config,original)
        try:prepare(DATASET,cfg)
        finally:validation.validate=original
    elif stage=='web':
        from src.web_features import augment
        augment(DATASET,cfg)
    elif stage=='peer':
        from src.peer_features import augment
        augment(DATASET,cfg)
    elif stage=='validate':
        from src.validate import validate
        validate_reference_schema(DATASET,cfg,validate)
    elif stage=='split':
        from src.make_splits import generate
        generate(DATASET,cfg,protocols=['S1','S3'])


def prepare_replication_splits():
    original=ROOT/'splits'/DATASET;dest=ROOT/SPLITS/DATASET
    dest.mkdir(parents=True,exist_ok=True)
    for protocol,seeds in [('S1',[11,22,33]),('S3',[11,22])]:
        entries=json.loads((original/f'{protocol}.json').read_text());selected=[]
        for seed in seeds:
            source_seed=11 if protocol=='S3' else seed
            e=dict(next(e for e in entries if e['seed']==source_seed and e['fold']==0))
            e.update(seed=seed,split_seed=source_seed)
            for k in ['indices_file','unit_ids_file']:
                target=dest/e[k]
                if not target.exists():os.link(original/e[k],target)
            selected.append(e)
        write_json(dest/f'{protocol}.json',selected)
    files=set();h=hashlib.sha256()
    for protocol in ['S1','S3']:
        p=dest/f'{protocol}.json';files.add(p)
        for e in json.loads(p.read_text()):files.update(dest/e[k] for k in ['indices_file','unit_ids_file'])
    for p in sorted(files):h.update(p.name.encode());h.update(p.read_bytes())
    return h.hexdigest()


def configurations(split_sha):
    fingerprint=json.loads((ROOT/'data/processed'/DATASET/'data_manifest.json').read_text())['feature_table_sha256']
    configs=[];audit=[]
    for e in reference():
        old=e['config'];c=dict(old)
        c.update(dataset=DATASET,datasets=[DATASET],results=RESULTS,split_root=SPLITS,
                 study='sequential_r52_none_v1',dataset_fingerprint=fingerprint,split_manifest_sha256=split_sha)
        differences=[k for k in set(old)|set(c) if old.get(k)!=c.get(k)]
        assert set(differences)<=ALLOWED_DIFFERENCES
        configs.append(c);audit.append(dict(model=c['model'],protocol=c['protocol'],seed=c['seed'],
             r42_run=e['run_id'],r52_run=run_id(c),scientific_settings_identical=True,different_fields=sorted(differences)))
    write_json(REPORT/'configuration_parity.json',dict(passed=True,runs_checked=25,comparisons=audit))
    return configs


@contextlib.contextmanager
def runtime(c):
    import src.run_one as runner
    from src.sequential_r42 import SplitRoot
    root_before,load_before=runner.ROOT,runner.load_table
    features=json.loads((REPORT/'feature_schema.json').read_text())['features']
    def same_columns(path):
        df,_=load_before(path)
        missing=set(features)-set(df.columns)
        if missing:raise RuntimeError(f'r5.2 lacks reference input features: {sorted(missing)}')
        return df,features
    runner.ROOT=SplitRoot(ROOT/c['split_root']);runner.load_table=same_columns
    try:yield
    finally:runner.ROOT,runner.load_table=root_before,load_before


def child(command,log):
    env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('a',encoding='utf-8') as f:
        result=subprocess.run([sys.executable,'-u','-m','src.bootstrap','-m','src.sequential_r52',*command],
                              cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError(f'Exit {result.returncode}; inspect {log}')


def dataset_context():
    import pyarrow.parquet as pq
    frame=pq.read_table(ROOT/'data/processed'/DATASET/'user_day_features.parquet',columns=['user','date','label']).to_pandas()
    names=pq.ParquetFile(ROOT/'data/processed'/DATASET/'user_day_features.parquet').schema_arrow.names
    features=json.loads((REPORT/'feature_schema.json').read_text())['features']
    assert not set(features)-set(names),'Reference feature unavailable; do not silently alter the schema'
    write_json(REPORT/'dataset_context.json',dict(user_days=len(frame),users=frame.user.nunique(),positive_days=int(frame.label.sum()),
        date_min=str(frame.date.min().date()),date_max=str(frame.date.max().date()),features=len(features),
        extra_columns_excluded=sorted(set(names)-set(features)-{'unit_id','user','date','label','insider_flag','insider_user_id','scenario_id'})))


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-config');p.add_argument('--prepare-stage');p.add_argument('--report-only',action='store_true');a=p.parse_args()
    if a.prepare_stage:prepare_stage(a.prepare_stage);return
    if a.run_config:
        c=json.loads((ROOT/a.run_config).read_text())
        actual=resolved(DATASET,c['protocol'],c['model'],'none',c['seed'])
        assert actual['implementation_hash']==c['implementation_hash'],'Shared scientific implementation changed'
        from src.run_one import execute
        with runtime(c):execute(c)
        return
    from filelock import FileLock
    REPORT.mkdir(parents=True,exist_ok=True);(ROOT/'logs').mkdir(exist_ok=True);configs=None
    with FileLock(str(ROOT/'logs/sequential_r52.lock'),timeout=0):
        try:
            freeze_features()
            if not a.report_only:
                for stage in ['prepare','web','peer','validate','split']:
                    status('preprocessing',f'r5.2: {stage}; unchanged shared pipeline')
                    print('PREPARATION',stage,flush=True)
                    child(['--prepare-stage',stage],ROOT/'logs/sequential_r52'/f'prepare_{stage}.log')
            dataset_context();configs=configurations(prepare_replication_splits())
            write_json(REPORT/'manifest.json',[dict(run_id=run_id(c),config=c) for c in configs])
            if not a.report_only:
                import torch
                if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; no CPU substitution')
                print('GPU',torch.cuda.get_device_name(0),'same scientific settings as r4.2; 25 runs',flush=True)
                for number,c in enumerate(configs,1):
                    rid=run_id(c)
                    if (ROOT/RESULTS/DATASET/'runs'/rid/'DONE').exists():continue
                    title=f'{number}/25 {c["model"]}/{c["protocol"]}/seed{c["seed"]}'
                    status('training',title,configs);print('START',title,rid,flush=True)
                    path=ROOT/'configs/sequential_r52_runs'/f'{rid}.json';write_json(path,c)
                    start=time.perf_counter();child(['--run-config',str(path.relative_to(ROOT))],ROOT/'logs/sequential_r52/runs'/f'{rid}.log')
                    print('DONE',rid,'seconds',round(time.perf_counter()-start,1),flush=True)
                    from src.sequential_r52_report import report
                    report(configs)
            from src.sequential_r52_report import report
            status('reporting','Final verification, tables and figures',configs);report(configs,figures=True)
            done=all((ROOT/RESULTS/DATASET/'runs'/run_id(c)/'DONE').exists() for c in configs)
            status('complete' if done else 'partial','r5.2 replication complete' if done else 'Partial reports refreshed',configs)
        except Exception as exc:
            status('stopped',str(exc),configs,error=str(exc));raise


if __name__=='__main__':main()
