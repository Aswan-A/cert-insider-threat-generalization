"""S2/S4 user generalization and a three-seed r5.2 sequence-length check."""
import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

from src.config import ROOT, write_json
from src.run_one import run_id, resolved
from src.oneday_robustness import read, output, baseline, split_hash

REPORT = ROOT / 'reports/user_disjoint'
LOGS = ROOT / 'logs/user_disjoint'
RESULTS = 'results/user_disjoint'
EXPECTED = 27


def status(stage, records, current=None, error=None):
    planned = [e for e in records if e['execute']]
    done = sum((output(e['config'])/'DONE').exists() for e in planned)
    s = dict(stage=stage, completed=done, expected=EXPECTED, current=current, error=error,
             pid=os.getpid(), updated=datetime.now(timezone.utc).isoformat())
    write_json(REPORT/'status.json', s)
    (ROOT/'STATE.md').write_text('# Current study\n\n'
        'User-disjoint S2/S4: 24 runs; sequence-length replication: 3 new runs.\n'
        'Earlier 70 completed runs preserved.\n\n'
        f'Stage: {stage}\nCompleted: {done}/{EXPECTED}\nCurrent: {current}\nError: {error}\n'
        f'Updated UTC: {s["updated"]}\n\n'
        'Reports: reports/user_disjoint/RESULTS.md\n'
        'Status: reports/user_disjoint/status.json\n'
        'Resume: myenv/Scripts/python.exe -m src.bootstrap -m src.user_disjoint_study\n', encoding='utf-8')


def snapshot():
    sources = []
    for dataset in ['r4.2','r5.2']:
        sources += baseline(dataset)
    sources += read(ROOT/'reports/oneday_robustness/manifest.json')
    return {str(output(e['config']).relative_to(ROOT)/name): hashlib.sha256((output(e['config'])/name).read_bytes()).hexdigest()
            for e in sources for name in ['config.json','metrics.json','DONE']}


def prepare():
    import numpy as np
    from src.shared import load_table, make_split, make_val, check_split_integrity, split_audit
    from src.make_splits import validation
    records, audits = [], []
    write_json(REPORT/'original_artifact_hashes.json', snapshot())
    for dataset in ['r4.2','r5.2']:
        previous = baseline(dataset)
        def source(model, protocol, seed=11):
            return next(e for e in previous if e['config']['model']==model and
                        e['config']['protocol']==protocol and e['config']['seed']==seed)
        for e in previous:
            if e['config']['model'] in ['xgb','lstm']:
                records.append(dict(kind='baseline', execute=False, **e))
        df, _ = load_table(ROOT/'data/processed'/dataset/'user_day_features.parquet')
        folder = ROOT/'splits/user_disjoint'/dataset
        folder.mkdir(parents=True, exist_ok=True)
        df[['unit_id']].to_parquet(folder/'unit_ids.parquet', index=False)
        for protocol in ['S2','S4']:
            entries = []
            for seed in [11,22,33]:
                cfg = copy.deepcopy(source('xgb','S1')['config'])
                tr, te = make_split(df, protocol, seed, cfg['train_frac'], cfg['gap_days'])
                check_split_integrity(df, protocol, tr, te, cfg['gap_days'])
                fit, val = validation(df, tr, protocol, seed, cfg)
                _, vr = make_val(df, tr, 'random', seed, cfg['val_frac'], cfg['gap_days'])
                _, vt = make_val(df, tr, 'temporal', seed, cfg['val_frac'], cfg['gap_days'])
                held_users = set(df.user.iloc[val])
                vr = vr[df.user.iloc[vr].isin(held_users)]
                vt = vt[df.user.iloc[vt].isin(held_users)]
                fit = np.setdiff1d(fit, np.union1d(vr, vt))
                partitions = dict(fit=fit, val=val, test=te, val_random=vr, val_temporal=vt)
                for name, ix in partitions.items():
                    assert len(ix), (dataset, protocol, seed, name, 'empty')
                    if name != 'fit':
                        # Random calibration is a diagnostic across the outer
                        # training timeline, on unseen validation users. S4's
                        # headline temporal calibration still requires the gap.
                        check_protocol = 'S2' if name == 'val_random' else protocol
                        check_split_integrity(df, check_protocol, fit, ix, cfg['gap_days'])
                    if name not in ['test','fit']:
                        assert not set(df.user.iloc[ix]) & set(df.user.iloc[te])
                assert set(df.user.iloc[vr]) <= held_users and set(df.user.iloc[vt]) <= held_users
                filename = f'{protocol}_{seed}_0.npz'
                np.savez_compressed(folder/filename, **{k:v.astype('int32') for k,v in partitions.items()})
                entries.append(dict(seed=seed, fold=0, split_seed=seed,
                    indices_file=filename, unit_ids_file='unit_ids.parquet'))
                a = dict(dataset=dataset, protocol=protocol, seed=seed,
                    **{k:split_audit(df,v) for k,v in partitions.items()})
                a.update(underpowered=a['test']['n_pos']<10 or a['test']['n_insiders']<3,
                    zero_positive_test=a['test']['n_pos']==0,
                    zero_positive_fit=a['fit']['n_pos']==0,
                    zero_positive_calibration={k:a[k]['n_pos']==0 for k in ['val','val_random','val_temporal']},
                    fit_test_users_disjoint=True, fit_validation_users_disjoint=True,
                    fit_calibration_users_disjoint=True, test_calibration_users_disjoint=True)
                a['scenario_counts'] = {k:df.iloc[v].loc[lambda x:x.label==1].scenario_id.value_counts().to_dict()
                                        for k,v in partitions.items()}
                audits.append(a)
                for model in ['xgb','lstm']:
                    c = copy.deepcopy(source(model,'S1' if protocol=='S2' else 'S3')['config'])
                    c.update(protocol=protocol,seed=seed,split_root='splits/user_disjoint',
                        split_design='user-disjoint fit/validation/test; seed changes users and model randomness')
                    records.append(dict(kind='user_disjoint',execute=True,config=c))
            write_json(folder/f'{protocol}.json',entries)
        # Seed 33 extends the fixed S3 partition without altering baseline files.
        source_dir = ROOT/source('lstm','S3')['config']['split_root']/dataset
        entry = next(e for e in read(source_dir/'S3.json') if e['seed']==11)
        for name in ['indices_file','unit_ids_file']:
            dest = folder/entry[name]
            if not dest.exists(): os.link(source_dir/entry[name],dest)
        write_json(folder/'S3.json',[dict(entry,seed=s,split_seed=11) for s in [11,22,33]])
        sha = split_hash(folder)
        for e in records:
            if e['execute'] and e['config']['dataset']==dataset:
                e['config']['split_manifest_sha256']=sha
        if dataset=='r5.2':
            for seed, window in [(22,1),(33,14),(33,1)]:
                c=copy.deepcopy(source('lstm','S3')['config'])
                c.update(seed=seed,window_days=window,split_root='splits/user_disjoint',split_manifest_sha256=sha)
                records.append(dict(kind='window_repeat',execute=True,config=c))
        del df
    prior_window=next(e for e in read(ROOT/'reports/oneday_robustness/manifest.json')
        if e['kind']=='window1' and e['config']['dataset']=='r5.2' and e['config']['protocol']=='S3')
    records.append(dict(kind='window_reference',execute=False,run_id=prior_window['run_id'],config=prior_window['config']))
    for e in records:
        c=e['config']
        if e['execute']:
            c.update(results=RESULTS,study='user_disjoint_v1',ablation=e['kind'])
            e['run_id']=run_id(c)
        else:
            assert (output(c)/'DONE').exists()
        actual=resolved(c['dataset'],c['protocol'],c['model'],'none',c['seed'])
        assert actual['implementation_hash']==c['implementation_hash'],'Shared source changed'
    assert sum(e['execute'] for e in records)==EXPECTED
    assert len({e['run_id'] for e in records})==len(records)
    records.sort(key=lambda e:(not e['execute'], e['kind']=='window_repeat',e['config']['dataset'],
                              e['config']['model'], e['config']['protocol'],e['config']['seed'],e['config']['window_days']))
    write_json(REPORT/'split_audit.json',audits)
    write_json(REPORT/'manifest.json',records)
    write_json(REPORT/'design.json',dict(new_runs=EXPECTED,user_disjoint_runs=24,window_replication_runs=3,
        datasets=['r4.2','r5.2'],models=['xgb','lstm'],protocols=['S2','S4'],seeds=[11,22,33],
        training_budget_hours=20,overall_budget_hours=24,imbalance='none',schema_features=220,
        original_settings_preserved=True, window_comparison='r5.2 S3 windows 1/14, three model seeds, fixed split seed 11',
        validation='Held users from outer training population; S4 also has temporal embargo. Calibration restricted to validation users.',
        deployment='Unseen users with historical unlabelled behavior available; not zero-history cold start.',
        user_stratification='Known insider and non-insider users stratified using existing shared split function; label-informed evaluation design.',
        partition_policy='Preselected seeds retained even if underpowered or single-class; no score-based replacement.',
        limitations=['S1/S3 versus S2/S4 change training populations and test users; differences are descriptive, not causal leakage effects.',
            'S2/S4 seeds change both user membership and model randomness; S3 repeated seeds change only model randomness.',
            'Original S1 has three seeds; original S3 has two. Window-specific added S3 seed33 is separate from factorial summary.',
            'G2 remains present in both window-length settings; frozen checkpoints are not reused for new user partitions.']))
    return records


def verify_split(c, pred):
    import numpy as np
    import pandas as pd
    folder=ROOT/c['split_root']/c['dataset']
    entry=next(e for e in read(folder/f'{c["protocol"]}.json') if e['seed']==c['seed'] and e['fold']==0)
    ids=pd.read_parquet(folder/entry['unit_ids_file']).unit_id
    with np.load(folder/entry['indices_file']) as split:
        assert np.array_equal(pred.unit_id.values,ids.iloc[split['test']].values)


def report(records, final=False):
    import numpy as np
    import pandas as pd
    import joblib
    from sklearn.metrics import average_precision_score,roc_auc_score,precision_score,recall_score,f1_score,accuracy_score,confusion_matrix
    from src.sequential_r42_report import write_csv
    from src.xgb_r42_report import table
    def export(df,name): write_csv(df,REPORT/name)
    keys=['pr_auc','roc_auc','precision','recall','f1','accuracy','mcc','balanced_acc','fpr',
          'recall_at_fpr1','recall_at_fpr0.1','user_recall','alerts_per_day','alerts_per_1000_users_per_day',
          'alerts_per_1000_user_days','train_s','infer_s_per_1k','n_test','n_test_pos','n_test_insiders','prevalence','underpowered']
    rows, policies, intervals, scenarios, months, actors, checks=[],[],[],[],[],[],[]
    schema=read(ROOT/'reports/sequential_r52/feature_schema.json')['features']
    for e in records:
        c=e['config'];out=output(c)
        if not (out/'DONE').exists(): continue
        m=read(out/'metrics.json')
        meta=dict(dataset=c['dataset'],model=c['model'],protocol=c['protocol'],seed=c['seed'],
                  window_days=c['window_days'],kind=e['kind'],new_run=e['execute'],run_id=e['run_id'])
        if e['execute']:
            mark=REPORT/'audits'/f'{e["run_id"]}.json'
            if not mark.exists() or final:
                pred=pd.read_parquet(out/'predictions.parquet');y=pred.y_true;s=pred.y_score
                assert len(pred)==m['n_test'] and int(y.sum())==m['n_test_pos'] and pred.unit_id.is_unique
                assert np.isfinite(s).all() and read(out/'config.json')==c
                assert joblib.load(out/'preprocessing.joblib')['features']==schema
                assert m['headline_policy']==('T2' if c['protocol']=='S4' or c['protocol']=='S3' else 'T1')
                t=m['thresholds'][m['headline_policy']];t=np.inf if t is None else t
                hit=s>=t
                recomputed=dict(precision=precision_score(y,hit,zero_division=0),recall=recall_score(y,hit,zero_division=0),
                    f1=f1_score(y,hit,zero_division=0),accuracy=accuracy_score(y,hit))
                if y.nunique()==2:
                    recomputed.update(pr_auc=average_precision_score(y,s),roc_auc=roc_auc_score(y,s))
                for k,v in recomputed.items(): assert np.isclose(v,m[k],rtol=1e-8,atol=1e-10),(e['run_id'],k)
                tn,fp,fn,tp=confusion_matrix(y,hit,labels=[0,1]).ravel()
                assert [int(tp),int(fp),int(fn),int(tn)]==[m[k] for k in ['tp','fp','fn','tn']]
                verify_split(c,pred)
                for name in ['validation','calibration_random','calibration_temporal']:
                    cal=pd.read_parquet(out/f'{name}_predictions.parquet',columns=['unit_id','user'])
                    assert not set(cal.unit_id)&set(pred.unit_id)
                    if c['protocol'] in ['S2','S4']: assert not set(cal.user)&set(pred.user)
                assert (out/('model.ubj' if c['model']=='xgb' else 'model.pt')).exists() or m['training_degenerate']
                if 'alert_exposure_normalisation' not in m:
                    from src.alert_burden import update
                    update(pred,m,c['bootstrap_n'],c['seed']);write_json(out/'metrics.json',m)
                write_json(mark,dict(run_id=e['run_id'],passed=True,metrics_recomputed=recomputed,
                                     test_membership_verified=True,calibration_separation_verified=True))
                if final:
                    pred=pred.assign(detected=hit,month=pd.to_datetime(pred.date).dt.to_period('M').astype(str))
                    for month,g in pred.groupby('month'):
                        months.append(dict(**meta,month=month,n=len(g),positive_days=int(g.y_true.sum()),
                            precision=precision_score(g.y_true,g.detected,zero_division=0),
                            recall=recall_score(g.y_true,g.detected,zero_division=0),f1=f1_score(g.y_true,g.detected,zero_division=0)))
                    for scenario,g in pred.loc[pred.y_true==1].groupby('scenario_id'):
                        scenarios.append(dict(**meta,scenario_id=scenario,positive_days=len(g),recall=float(g.detected.mean())))
                    for user,g in pred.loc[pred.y_true==1].groupby('user'):
                        actors.append(dict(**meta,user=user,positive_days=len(g),detected_days=int(g.detected.sum()),missed_all=not g.detected.any()))
            checks.append(read(mark))
        rows.append(dict(**meta,**{k:m.get(k) for k in keys}))
        for policy,values in m['policies'].items(): policies.append(dict(**meta,policy=policy,**values))
        for metric,values in m.get('cluster_bootstrap_intervals',{}).items(): intervals.append(dict(**meta,metric=metric,**values))
    df=pd.DataFrame(rows);export(df,'metrics_per_run.csv')
    export(pd.DataFrame(policies),'threshold_policies.csv');export(pd.DataFrame(intervals),'user_cluster_intervals.csv')
    factorial=df.loc[df.kind.isin(['baseline','user_disjoint'])].copy()
    group=['dataset','model','protocol']
    selected=['pr_auc','precision','recall','f1','accuracy','mcc','user_recall']
    summary=factorial.groupby(group)[selected].agg(['mean','std'])
    summary.columns=['_'.join(col) for col in summary.columns]
    summary=summary.join(factorial.groupby(group).agg(n_seeds=('seed','nunique'),
        min_positive_days=('n_test_pos','min'),min_malicious_users=('n_test_insiders','min'),
        underpowered_runs=('underpowered','sum'))).reset_index()
    export(summary,'protocol_comparison.csv')
    window=df.loc[(df.dataset=='r5.2')&(df.model=='lstm')&(df.protocol=='S3')&
                  df.kind.isin(['baseline','window_reference','window_repeat'])].copy()
    export(window,'window_comparison_per_seed.csv')
    if not window.empty:
        pairs=window.pivot(index='seed',columns='window_days',values=['pr_auc','precision','recall','f1','accuracy'])
        differences=[]
        for seed in pairs.index:
            if all((metric,w) in pairs.columns for metric in ['pr_auc','f1'] for w in [1,14]):
                differences.append(dict(seed=seed,**{f'delta_{metric}_w1_minus_w14':pairs.loc[seed,(metric,1)]-pairs.loc[seed,(metric,14)]
                    for metric in ['pr_auc','precision','recall','f1','accuracy']}))
        export(pd.DataFrame(differences),'window_paired_differences.csv')
    done=sum((output(e['config'])/'DONE').exists() for e in records if e['execute'])
    write_json(REPORT/'verification.json',dict(passed=True,verified_new_runs=len(checks),completed_new_runs=done,expected=EXPECTED,runs=checks))
    if final:
        for name,values in [('monthly_metrics',months),('scenario_recall',scenarios),('actor_detection',actors)]:export(pd.DataFrame(values),name+'.csv')
        expected=read(REPORT/'original_artifact_hashes.json')
        assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==sha for p,sha in expected.items()),'Original artifacts changed'
        write_json(REPORT/'preservation_audit.json',dict(passed=True,original_runs=70,files_checked=len(expected)))
        figures(summary,window)
    text='# User-disjoint evaluation and sequence-length replication\n\n'
    text+=f'{done}/{EXPECTED} new runs completed and verified. Original 70 runs are preserved.\n\n'
    text+=('S1 random user-days and S3 chronological/shared-user results are reused. S2 holds users out over the full timeline; '
           'S4 holds users out and tests strictly after the 80% date cutoff, with a seven-day embargo. '
           'Both releases use XGBoost and LSTM, seeds 11/22/33, natural imbalance and the frozen 220 inputs. '
           'Training code, scaling, architecture, optimization and eight-epoch/patience-three budget match the baseline. '
           'Each user-disjoint seed changes both users and model randomness. S1 has three baseline seeds; S3 has two.\n\n'
           'Fit, validation and test users are disjoint. Both threshold calibrations use only held-out validation users. '
           'S4 validation additionally follows fit dates with the embargo. T1 is random calibration for S1/S2; '
           'T2 is temporal calibration for S3/S4. Thresholds never use test labels except the explicitly named oracle diagnostic. '
           'All fitted transformations see fit rows only. Past unlabelled behavior of unseen users is available for features/windows; '
           'this is not zero-history cold start. User partitions stratify known insiders using the existing label-informed evaluation algorithm.\n\n')
    text+='## Protocol results\n\n'+table(summary,['dataset','model','protocol','n_seeds','pr_auc_mean','pr_auc_std','precision_mean','recall_mean','f1_mean','accuracy_mean','min_malicious_users','underpowered_runs'])+'\n\n'
    text+='## Sequence-length replication\n\n'+table(window,['seed','window_days','pr_auc','precision','recall','f1','accuracy'])+'\n\n'
    text+=('The window experiment fixes S3 membership to split seed 11 and changes only window length within each model seed. '
           'Previously completed seed11 window1 and seed11/22 window14 are reused; seed22 window1 and seed33 windows1/14 are new. '
           'Window1 still contains G2 engineered history. Three model seeds assess consistency, not independent test populations.\n\n'
           '## Interpretation limits\n\n'
           'Scores across protocols change training size and test populations; differences are descriptive, not isolated causal estimates of leakage. '
           'Preselected seeds are retained even if low powered. Inspect split_audit.json and per-run positive counts. '
           'Seed standard deviations are not confidence intervals. User-cluster intervals condition on the fitted model and chosen threshold; '
           'rare malicious users can make those intervals unstable. These follow-up experiments were motivated by earlier observed test results.\n\n'
           '## Reproduction and outputs\n\n'
           'Entry point: `myenv/Scripts/python.exe -m src.bootstrap -m src.user_disjoint_study`. '
           '`src/user_disjoint_study.py` creates isolated partitions using unchanged `src/make_splits.py` and `Code/Common/common.py`; '
           '`src/run_one.py`, `src/shared.py`, `src/models/xgb.py`, `src/models/lstm.py` and `src/models/recurrent.py` train/evaluate unchanged. '
           'Runtime schema routing uses `src/sequential_r52.py`; each model family retains its separate Python module. '
           '`manifest.json` contains configs plus reused references, `design.json` freezes scope, '
           '`split_audit.json` records partition power/separation, and `verification.json` recomputes completed scores from predictions. '
           'Per-run models, checkpoints, preprocessors and predictions are saved under `results/user_disjoint/`. '
           'Final reports include policy metrics, cluster intervals, scenarios, monthly metrics, actor detections and figures.\n')
    (REPORT/'RESULTS.md').write_text(text,encoding='utf-8')


def figures(summary,window):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    directory=REPORT/'figures';directory.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
    for ax,dataset in zip(axes,['r4.2','r5.2']):
        for model in ['xgb','lstm']:
            sub=summary.loc[(summary.dataset==dataset)&(summary.model==model)].set_index('protocol').reindex(['S1','S2','S3','S4'])
            ax.errorbar(range(4),sub.pr_auc_mean,yerr=sub.pr_auc_std,marker='o',capsize=3,label=model.upper())
        ax.set_xticks(range(4),['S1','S2','S3','S4']);ax.set_title(dataset);ax.set_ylim(0,1.02)
        ax.set_xlabel('Evaluation protocol');ax.grid(alpha=.2);ax.legend()
    axes[0].set_ylabel('Average precision (mean ± seed SD)');fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(directory/f'protocol_ap.{ext}',dpi=200)
    plt.close(fig)
    if not window.empty:
        fig,ax=plt.subplots(figsize=(5,4))
        for seed,g in window.groupby('seed'):
            g=g.sort_values('window_days');ax.plot(g.window_days,g.pr_auc,marker='o',label=f'Seed {seed}')
        ax.set_xticks([1,14]);ax.set_xlabel('Sequence length (days)');ax.set_ylabel('Average precision')
        ax.set_title('r5.2 LSTM chronological evaluation');ax.legend();ax.grid(alpha=.2);fig.tight_layout()
        for ext in ['png','pdf']:fig.savefig(directory/f'window_replication.{ext}',dpi=200)
        plt.close(fig)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run-id');ap.add_argument('--report-only',action='store_true');args=ap.parse_args()
    REPORT.mkdir(parents=True,exist_ok=True);LOGS.mkdir(parents=True,exist_ok=True)
    if args.run_id:
        c=next(e['config'] for e in read(REPORT/'manifest.json') if e['run_id']==args.run_id)
        actual=resolved(c['dataset'],c['protocol'],c['model'],'none',c['seed'])
        assert actual['implementation_hash']==c['implementation_hash']
        from src.run_one import execute
        from src.sequential_r52 import runtime
        with runtime(c):execute(c)
        return
    from filelock import FileLock
    with FileLock(str(LOGS/'worker.lock'),timeout=0):
        records=[]
        try:
            status('preflight',records,'Audit unseen-user partitions and freeze configurations')
            records=read(REPORT/'manifest.json') if (REPORT/'manifest.json').exists() else prepare()
            if not args.report_only:
                import torch
                assert torch.cuda.is_available(),'CUDA unavailable; no CPU fallback'
                print('GPU:',torch.cuda.get_device_name(0),flush=True)
                p=REPORT/'budget.json'
                if not p.exists():
                    now=time.time();write_json(p,dict(start_unix=now,training_deadline_unix=now+20*3600,overall_deadline_unix=now+24*3600))
                deadline=read(p)['training_deadline_unix']
                planned=[e for e in records if e['execute']]
                for i,e in enumerate(planned,1):
                    if (output(e['config'])/'DONE').exists():continue
                    remaining=deadline-time.time()
                    if remaining<=0:
                        report(records,final=True);status('budget_exhausted',records);return
                    c=e['config'];title=f'{i}/{EXPECTED} {c["dataset"]}/{c["model"]}/{c["protocol"]}/seed{c["seed"]}/W{c["window_days"]}'
                    status('running',records,title);print('START',title,e['run_id'],flush=True)
                    env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
                    with (LOGS/(e['run_id']+'.log')).open('a',encoding='utf-8') as log:
                        result=subprocess.run([sys.executable,'-u','-m','src.bootstrap','-m','src.user_disjoint_study','--run-id',e['run_id']],
                            cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=remaining)
                    if result.returncode:raise RuntimeError(f'Run {e["run_id"]} exit {result.returncode}; see logs/user_disjoint')
                    report(records);print('DONE',title,flush=True)
            status('reporting',records);report(records,final=True)
            complete=all((output(e['config'])/'DONE').exists() for e in records if e['execute'])
            status('complete' if complete else 'partial',records)
        except subprocess.TimeoutExpired:
            report(records,final=True);status('budget_exhausted',records,error='20-hour training cap reached; checkpoints retained')
        except Exception as exc:
            status('failed',records,error=str(exc));raise


if __name__=='__main__':main()
