"""Separate, resumable 20-run robustness study; never edits baseline artefacts."""
import argparse
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

from src.config import ROOT, write_json
from src.run_one import run_id, resolved

REPORT = ROOT / 'reports/oneday_robustness'
RESULTS = 'results/oneday_robustness'
LOGS = ROOT / 'logs/oneday_robustness'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def output(c):
    return ROOT / c['results'] / c['dataset'] / 'runs' / run_id(c)


def baseline(dataset):
    tag = dataset.replace('.', '')
    return read(ROOT / f'reports/sequential_{tag}/manifest.json')


def split_hash(folder):
    h = hashlib.sha256()
    for p in sorted(folder.iterdir()):
        if p.suffix in {'.json', '.npz', '.parquet'}:
            h.update(p.name.encode()); h.update(p.read_bytes())
    return h.hexdigest()


def prepare():
    import numpy as np
    from src.shared import load_table, make_split, make_val, check_split_integrity, split_audit
    from src.make_splits import validation
    records, audits = [], []
    for dataset in ['r4.2', 'r5.2']:
        old = baseline(dataset)
        def source(model, protocol):
            return next(e for e in old if e['config']['model'] == model
                        and e['config']['protocol'] == protocol and e['config']['seed'] == 11)
        df, _ = load_table(ROOT / 'data/processed' / dataset / 'user_day_features.parquet')
        for fraction in [.6, .7]:
            folder = ROOT / f'splits/oneday_robustness/cutoff{int(fraction*100)}' / dataset
            folder.mkdir(parents=True, exist_ok=True)
            cfg = dict(source('xgb', 'S3')['config'], train_frac=fraction)
            tr, te = make_split(df, 'S3', 11, fraction, cfg['gap_days'])
            fit, val = validation(df, tr, 'S3', 11, cfg)
            _, vr = make_val(df, tr, 'random', 11, cfg['val_frac'], cfg['gap_days'])
            _, vt = make_val(df, tr, 'temporal', 11, cfg['val_frac'], cfg['gap_days'])
            fit = np.setdiff1d(fit, np.union1d(vr, vt))
            for other in [te, val, vr, vt]:
                assert not np.intersect1d(fit, other).size
            for other in [te, val, vt]:
                check_split_integrity(df, 'S3', fit, other, cfg['gap_days'])
            assert not np.intersect1d(te, np.union1d(vr, vt)).size
            df[['unit_id']].to_parquet(folder / 'unit_ids.parquet', index=False)
            np.savez_compressed(folder / 'S3_11_0.npz', **{k: v.astype('int32') for k, v in
                dict(fit=fit, val=val, test=te, val_random=vr, val_temporal=vt).items()})
            write_json(folder / 'S3.json', [dict(seed=11, fold=0, indices_file='S3_11_0.npz',
                                               unit_ids_file='unit_ids.parquet')])
            a = dict(dataset=dataset, train_frac=fraction,
                     **{k: split_audit(df, v) for k, v in dict(fit=fit, val=val, test=te).items()})
            a['underpowered'] = a['test']['n_pos'] < 10 or a['test']['n_insiders'] < 3
            # Cutoffs fixed in advance; no outcome-based replacements.
            assert a['fit']['n_pos'] and a['val']['n_pos'] and a['test']['n_pos'], a
            audits.append(a)
            for model in ['xgb', 'lstm']:
                e = source(model, 'S3'); c = copy.deepcopy(e['config'])
                c.update(train_frac=fraction, split_root=str(folder.parent.relative_to(ROOT)).replace('\\', '/'),
                         split_manifest_sha256=split_hash(folder))
                records.append(dict(kind=f'cutoff{int(fraction*100)}', baseline=e['run_id'], config=c))
        for model in ['lstm', 'gru']:
            e = source(model, 'S3'); c = copy.deepcopy(e['config'])
            c.update(epochs=20, patience=5)
            records.append(dict(kind='convergence20', baseline=e['run_id'], config=c))
        for protocol in ['S1', 'S3']:
            e = source('xgb', protocol); c = copy.deepcopy(e['config'])
            c['feature_groups'] = ['G1', 'G3']
            records.append(dict(kind='no_G2', baseline=e['run_id'], config=c))
            e = source('lstm', protocol); c = copy.deepcopy(e['config']); c['window_days'] = 1
            records.append(dict(kind='window1', baseline=e['run_id'], config=c))
        del df
    # Complete the short controlled history contrasts before longer convergence runs.
    priority = {'no_G2': 0, 'window1': 1, 'cutoff60': 2, 'cutoff70': 2, 'convergence20': 3}
    records.sort(key=lambda e: (priority[e['kind']], e['config']['dataset'], e['config']['model']))
    for e in records:
        c = e['config']
        c.update(results=RESULTS, study='oneday_robustness_v1', ablation='robust_' + e['kind'])
        current = resolved(c['dataset'], c['protocol'], c['model'], 'none', 11)
        assert c['implementation_hash'] == current['implementation_hash'], 'Baseline scientific source changed'
        assert output(next(x['config'] for x in baseline(c['dataset']) if x['run_id'] == e['baseline'])).joinpath('DONE').exists()
        e['run_id'] = run_id(c)
    assert len(records) == 20 and len({e['run_id'] for e in records}) == 20
    write_json(REPORT / 'split_audit.json', audits)
    write_json(REPORT / 'manifest.json', records)
    write_json(REPORT / 'design.json', dict(expected_runs=20, seed=11, imbalance='none',
        cutoff_fractions=[.6, .7], baseline_fraction=.8, maximum_wall_hours=24,
        training_wall_hours=20, convergence=dict(max_epochs=20, patience=5,
        warm_start='copied baseline final epoch checkpoint, including optimizer and RNG state'),
        limitations=['Single-seed sensitivity analyses, not new multi-seed estimates.',
                    'Changing window14 to window1 retains G2 engineered history features.',
                    'Cutoff comparisons change training duration and test populations together.',
                    'Convergence changes both maximum epochs and patience; a training-budget sensitivity.',
                    'Previously observed baseline tests motivate this exploratory follow-up; no untouched final holdout.']))
    return records


def state(stage, records, current=None, error=None):
    completed = sum((output(e['config']) / 'DONE').exists() for e in records)
    s = dict(stage=stage, completed=completed, expected=20, current=current, error=error,
             updated=datetime.now(timezone.utc).isoformat(), pid=os.getpid())
    write_json(REPORT / 'status.json', s)
    (ROOT / 'STATE.md').write_text('# Current experiment status\n\n'
        'Additional one-day robustness study. Original 50 runs preserved.\n\n'
        f'Stage: {stage}\nCompleted: {completed}/20\nCurrent: {current}\nError: {error}\n'
        f'Updated UTC: {s["updated"]}\n\n'
        'Status: reports/oneday_robustness/status.json\n'
        'Results: reports/oneday_robustness/RESULTS.md\n'
        'Resume: myenv/Scripts/python.exe -m src.bootstrap -m src.oneday_robustness\n', encoding='utf-8')


def child_run(e):
    c = e['config']
    from src.run_one import execute
    from src.sequential_r52 import runtime
    if e['kind'] == 'convergence20':
        old = next(x['config'] for x in baseline(c['dataset']) if x['run_id'] == e['baseline'])
        src = output(old) / 'ckpt/final/latest.pt'; dest = output(c) / 'ckpt/final/latest.pt'
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src, dest)
            write_json(output(c) / 'warm_start.json', dict(source=str(src),
                sha256=hashlib.sha256(src.read_bytes()).hexdigest(), baseline_run=e['baseline']))
    actual = resolved(c['dataset'], c['protocol'], c['model'], 'none', 11)
    assert actual['implementation_hash'] == c['implementation_hash']
    with runtime(c):
        execute(c)


def csv(frame, name):
    path = REPORT / name
    content = frame.to_csv(index=False)
    if path.exists() and path.read_text(encoding='utf-8') == content:
        return
    try:
        path.write_text(content, encoding='utf-8')
    except PermissionError:
        path.with_name(path.stem + '.latest.csv').write_text(content, encoding='utf-8')


def report(records, diagnostics=False):
    import numpy as np
    import pandas as pd
    import joblib
    from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, f1_score, accuracy_score
    from src.xgb_r42_report import table
    features = read(ROOT / 'reports/sequential_r52/feature_schema.json')['features']
    rows, audits, policies, intervals, monthly, actors, scenarios = [], [], [], [], [], [], []
    for e in records:
        c = e['config']; out = output(c)
        if not (out / 'DONE').exists():
            continue
        m = read(out / 'metrics.json'); pred = pd.read_parquet(out / 'predictions.parquet')
        y, score = pred.y_true.values, pred.y_score.values
        hit = score >= m['thresholds'][m['headline_policy']]
        computed = dict(pr_auc=average_precision_score(y, score), roc_auc=roc_auc_score(y, score),
            precision=precision_score(y, hit, zero_division=0), recall=recall_score(y, hit, zero_division=0),
            f1=f1_score(y, hit, zero_division=0), accuracy=accuracy_score(y, hit))
        for k, v in computed.items():
            assert np.isclose(m[k], v, rtol=1e-7, atol=1e-9), (e['run_id'], k, m[k], v)
        groups = read(ROOT / c['processed'] / c['dataset'] / 'feature_groups.json')
        expected = [f for f in features if groups[f] in c['feature_groups']]
        assert joblib.load(out / 'preprocessing.joblib')['features'] == expected
        assert len(pred) == m['n_test'] and pred.unit_id.is_unique
        for name in ['random', 'temporal']:
            cp = pd.read_parquet(out / f'calibration_{name}_predictions.parquet', columns=['unit_id'])
            assert not set(cp.unit_id).intersection(pred.unit_id)
        old = next(x['config'] for x in baseline(c['dataset']) if x['run_id'] == e['baseline'])
        bm = read(output(old) / 'metrics.json')
        row = dict(dataset=c['dataset'], model=c['model'], protocol=c['protocol'], kind=e['kind'],
                   seed=11, run_id=e['run_id'], baseline_run=e['baseline'], features=len(expected),
                   **{k:m.get(k) for k in ['pr_auc','roc_auc','precision','recall','f1','accuracy','mcc',
                      'n_test','n_test_pos','n_test_insiders','train_s','underpowered']})
        row.update({f'baseline_{k}': bm[k] for k in ['pr_auc','f1','precision','recall','accuracy']})
        row.update({f'delta_{k}': m[k]-bm[k] for k in ['pr_auc','f1','precision','recall','accuracy']})
        if e['kind'] == 'convergence20':
            import torch
            ck = torch.load(out / 'ckpt/final/latest.pt', map_location='cpu', weights_only=False)
            row.update(epochs_reached=ck['epoch']+1, best_validation_ap=float(ck['best']),
                       train_time_scope='additional continuation only')
        rows.append(row); audits.append(dict(run_id=e['run_id'], passed=True, independently_recomputed=computed))
        for policy, values in m['policies'].items():
            policies.append(dict(dataset=c['dataset'], kind=e['kind'], run_id=e['run_id'], policy=policy, **values))
        for metric, values in m.get('cluster_bootstrap_intervals', {}).items():
            intervals.append(dict(run_id=e['run_id'], metric=metric, **values))
        if diagnostics:
            pred = pred.assign(detected=hit, month=pd.to_datetime(pred.date).dt.to_period('M').astype(str))
            for month, g in pred.groupby('month'):
                monthly.append(dict(run_id=e['run_id'], month=month, n=len(g), positives=int(g.y_true.sum()),
                    precision=precision_score(g.y_true,g.detected,zero_division=0),
                    recall=recall_score(g.y_true,g.detected,zero_division=0),
                    f1=f1_score(g.y_true,g.detected,zero_division=0),
                    pr_auc=average_precision_score(g.y_true,g.y_score) if g.y_true.sum() else None))
            for user, g in pred.loc[pred.y_true == 1].groupby('user'):
                actors.append(dict(run_id=e['run_id'], user=user, positive_days=len(g),
                    detected_days=int(g.detected.sum()), missed_all=not bool(g.detected.any())))
            for scenario, g in pred.loc[pred.y_true == 1].groupby('scenario_id'):
                scenarios.append(dict(run_id=e['run_id'], scenario_id=scenario, positive_days=len(g),
                    detected_days=int(g.detected.sum()), recall=float(g.detected.mean())))
    frame = pd.DataFrame(rows)
    csv(frame, 'metrics_per_run.csv'); csv(pd.DataFrame(policies), 'threshold_policies.csv')
    csv(pd.DataFrame(intervals), 'user_cluster_intervals.csv')
    write_json(REPORT / 'verification.json', dict(passed=True, verified_runs=len(audits), expected=20, runs=audits))
    if diagnostics:
        for name, values in [('monthly_metrics',monthly),('actor_detection',actors),('scenario_recall',scenarios)]:
            csv(pd.DataFrame(values), name+'.csv')
    text = '# One-day robustness follow-up\n\n'
    text += f'{len(rows)}/20 runs completed and independently verified. Original 50 runs are preserved.\n\n'
    text += ('Two releases; seed 11; natural imbalance; frozen 220-feature schema except the explicit G2 ablation; '
             'same shared training, scaling, validation and evaluation code. '
             'S1 uses random calibration T1; S3 uses temporal calibration T2. '
             'All thresholds and early stopping use validation labels. Oracle thresholds are diagnostic only.\n\n'
             'Cutoffs 60% and 70% use the same seven-day embargo and calibration reservation algorithm as the 80% baseline. '
             'They change both training coverage and test populations; differences are not causal estimates of time alone. '
             'Window 1 retains engineered G2 history; removing G2 is a separate XGBoost experiment. '
             'The 20-epoch/patience-5 check continues copied baseline optimizer, model and RNG checkpoints; '
             'its reported training time covers additional computation only.\n\n')
    if rows:
        text += table(frame, ['dataset','model','protocol','kind','pr_auc','precision','recall','f1','accuracy','delta_pr_auc','delta_f1'])+'\n\n'
        text += '## Observations\n\n'
        for r in rows:
            text += (f'- {r["dataset"]} {r["model"]} {r["protocol"]} {r["kind"]}: '
                     f'AP {r["pr_auc"]:.4f} ({r["delta_pr_auc"]:+.4f} vs seed-11 baseline); '
                     f'F1 {r["f1"]:.4f} ({r["delta_f1"]:+.4f}).\n')
    text += ('\n## Interpretation and limitations\n\n'
             'These are exploratory single-seed sensitivity checks motivated by previously viewed results. '
             'They do not establish statistical significance, model-family superiority, or acceptance at a venue. '
             'User-cluster intervals condition on each trained model and selected threshold; they do not capture training-seed uncertainty. '
             'Monthly and scenario subgroup results require their positive counts alongside scores. '
             'Accuracy is dominated by benign days; emphasize AP, precision, recall and F1. '
             'Convergence improvements support an optimization-budget explanation; unchanged results do not prove intrinsic architecture failure. '
             'History ablations test specific available information, not whether users have temporal behavior in general.\n\n'
             '## Files and reproduction\n\n'
             '`src/oneday_robustness.py` orchestrates cloned configs and isolated cutoffs; '
             '`src/run_one.py`, `src/shared.py`, `Code/Common/common.py`, and existing `src/models/` modules execute unchanged. '
             '`manifest.json` contains every resolved config and baseline pairing; `design.json` freezes the scope; '
             '`split_audit.json` records population counts; `verification.json` recomputes metrics from saved predictions. '
             'Per-run models, checkpoints, fitted preprocessors and predictions are under `results/oneday_robustness/`. '
             'Use the original `reports/RESEARCH_BRIEF_r4.2_r5.2.md` for the complete baseline methodology and results.\n')
    (REPORT / 'RESULTS.md').write_text(text, encoding='utf-8')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--run-id'); ap.add_argument('--report-only', action='store_true')
    args = ap.parse_args(); REPORT.mkdir(parents=True, exist_ok=True); LOGS.mkdir(parents=True, exist_ok=True)
    if args.run_id:
        e = next(e for e in read(REPORT / 'manifest.json') if e['run_id'] == args.run_id)
        child_run(e); return
    from filelock import FileLock
    with FileLock(str(LOGS / 'worker.lock'), timeout=0):
        records = []
        try:
            state('preflight', records, 'Freeze configs and audit chronological partitions')
            records = read(REPORT/'manifest.json') if (REPORT/'manifest.json').exists() else prepare()
            if not args.report_only:
                import torch
                assert torch.cuda.is_available(), 'CUDA unavailable; no silent CPU substitution'
                print('GPU:', torch.cuda.get_device_name(0), flush=True)
                budget_path = REPORT / 'budget.json'
                if not budget_path.exists():
                    start = time.time(); write_json(budget_path, dict(start_unix=start,
                        training_deadline_unix=start+20*3600, overall_deadline_unix=start+24*3600))
                deadline = read(budget_path)['training_deadline_unix']
                for i, e in enumerate(records, 1):
                    if (output(e['config']) / 'DONE').exists(): continue
                    remaining = deadline-time.time()
                    if remaining <= 0:
                        report(records, diagnostics=True); state('budget_exhausted', records); return
                    title = f'{i}/20 {e["config"]["dataset"]}/{e["config"]["model"]}/{e["config"]["protocol"]}/{e["kind"]}'
                    state('running', records, title); print('START', title, e['run_id'], flush=True)
                    env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
                    with (LOGS / (e['run_id']+'.log')).open('a', encoding='utf-8') as log:
                        result = subprocess.run([sys.executable,'-u','-m','src.bootstrap','-m','src.oneday_robustness',
                            '--run-id',e['run_id']], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=remaining)
                    if result.returncode: raise RuntimeError(f'Run {e["run_id"]} exited {result.returncode}; see logs/oneday_robustness')
                    report(records); print('DONE', title, flush=True)
            state('reporting', records); report(records, diagnostics=True)
            complete = all((output(e['config'])/'DONE').exists() for e in records)
            state('complete' if complete else 'partial', records)
        except subprocess.TimeoutExpired:
            report(records, diagnostics=True); state('budget_exhausted', records, error='20-hour training allocation reached; checkpoints retained')
        except Exception as exc:
            state('failed', records, error=str(exc)); raise


if __name__ == '__main__':
    main()
