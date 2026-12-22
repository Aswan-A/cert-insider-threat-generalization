"""Separate, resumable 52-run revision study; never edits earlier artefacts.

Variants, each cloned from a frozen earlier configuration with one change:
- no_G3: remove static psychometric/organizational inputs (user-identity proxies)
  from XGBoost S1/S3/S2 and LSTM S1/S3.
- refit: XGBoost/RF fitted on the complete outer training partition, removing the
  S1 calibration truncation and the S3 validation/calibration gap. Calibration rows
  are then in-sample, so only threshold-free ranking metrics are interpreted.
- class_weight: LSTM with positive-class loss weighting.
- tuned: LSTM with six validation-AP trials over the saved search space,
  maximum 20 epochs and patience five.
"""
import argparse
import copy
import hashlib
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np

from src.config import ROOT, write_json
from src.run_one import run_id, resolved
from src.oneday_robustness import read, output, baseline, split_hash

REPORT = ROOT / 'reports/revision_study'
RESULTS = 'results/revision_study'
LOGS = ROOT / 'logs/revision_study'
REFIT_SPLITS = ROOT / 'splits/revision_refit'
EXPECTED = 52


def user_disjoint():
    return [e for e in read(ROOT / 'reports/user_disjoint/manifest.json') if e['kind'] == 'user_disjoint']


def source(dataset, model, protocol, seed):
    pool = baseline(dataset) if protocol in ['S1', 'S3'] else user_disjoint()
    return next(e for e in pool if e['config']['dataset'] == dataset and e['config']['model'] == model
                and e['config']['protocol'] == protocol and e['config']['seed'] == seed)


def refit_splits(dataset, split_root):
    """Fit on the complete outer training partition; test rows are unchanged."""
    import pandas as pd
    from src.shared import load_table, make_split
    original = ROOT / split_root / dataset
    folder = REFIT_SPLITS / dataset
    folder.mkdir(parents=True, exist_ok=True)
    df, _ = load_table(ROOT / 'data/processed' / dataset / 'user_day_features.parquet')
    order = pd.read_parquet(original / 'unit_ids.parquet').unit_id
    assert np.array_equal(order.values, df.unit_id.values), 'Saved split unit order differs from input table'
    shutil.copy2(original / 'unit_ids.parquet', folder / 'unit_ids.parquet')
    audits = []
    for protocol in ['S1', 'S3']:
        entries = read(original / f'{protocol}.json')
        for name in sorted({e['indices_file'] for e in entries}):
            entry = next(e for e in entries if e['indices_file'] == name)
            with np.load(original / name) as saved:
                parts = {k: saved[k].astype('int64') for k in ['fit', 'val', 'test', 'val_random', 'val_temporal']}
            train, test = make_split(df, protocol, entry['split_seed'], .8, 7)
            assert np.array_equal(np.sort(test), np.sort(parts['test'])), (dataset, protocol, name)
            for key in ['fit', 'val', 'val_random', 'val_temporal']:
                assert np.isin(parts[key], train).all(), (dataset, protocol, name, key)
            assert not np.intersect1d(train, test).size
            np.savez_compressed(folder / name, fit=train.astype('int32'), val=parts['val'].astype('int32'),
                test=parts['test'].astype('int32'), val_random=parts['val_random'].astype('int32'),
                val_temporal=parts['val_temporal'].astype('int32'))
            audits.append(dict(dataset=dataset, protocol=protocol, indices_file=name, original_fit=len(parts['fit']),
                refit=len(train), test=len(test), original_fit_date_max=str(df.date.iloc[parts['fit']].max().date()),
                refit_date_max=str(df.date.iloc[train].max().date()), test_date_min=str(df.date.iloc[test].min().date()),
                original_fit_positive_days=int(df.label.iloc[parts['fit']].sum()), refit_positive_days=int(df.label.iloc[train].sum())))
        write_json(folder / f'{protocol}.json', entries)
    return audits


def prepare():
    records, audits = [], []

    def add(kind, e, **changes):
        c = copy.deepcopy(e['config']); c.update(changes)
        records.append(dict(kind=kind, baseline=e['run_id'], config=c))

    for dataset in ['r4.2', 'r5.2']:
        split_root = baseline(dataset)[0]['config']['split_root']
        audits += refit_splits(dataset, split_root)
        refit_root = str(REFIT_SPLITS.relative_to(ROOT)).replace('\\', '/')
        for protocol, seeds in [('S1', [11, 22, 33]), ('S3', [11, 22])]:
            for seed in seeds:
                add('no_G3', source(dataset, 'xgb', protocol, seed), feature_groups=['G1', 'G2'])
                for model in ['xgb', 'rf']:
                    add('refit', source(dataset, model, protocol, seed), split_root=refit_root,
                        split_manifest_sha256=split_hash(REFIT_SPLITS / dataset))
        for seed in [11, 22, 33]:
            add('no_G3', source(dataset, 'xgb', 'S2', seed), feature_groups=['G1', 'G2'])
        for protocol, seed in [('S1', 11), ('S3', 11)]:
            add('no_G3', source(dataset, 'lstm', protocol, seed), feature_groups=['G1', 'G2'])
        for protocol, seed in [('S1', 11), ('S3', 11), ('S3', 22)]:
            add('class_weight', source(dataset, 'lstm', protocol, seed), imbalance='class_weight')
            add('tuned', source(dataset, 'lstm', protocol, seed), tuning_trials=6, epochs=20, patience=5)
    # Cheap controlled contrasts first; tuned recurrent runs are the long tail.
    priority = {'no_G3': 0, 'refit': 1, 'class_weight': 2, 'tuned': 3}
    records.sort(key=lambda e: (priority[e['kind']], e['config']['model'] == 'rf', e['config']['dataset']))
    for e in records:
        c = e['config']
        c.update(results=RESULTS, study='revision_study_v1', ablation='revision_' + e['kind'])
        current = resolved(c['dataset'], c['protocol'], c['model'], c['imbalance'], c['seed'])
        assert c['implementation_hash'] == current['implementation_hash'], 'Scientific source changed since baseline'
        old = next(x for x in (baseline(c['dataset']) + user_disjoint()) if x['run_id'] == e['baseline'])
        assert (output(old['config']) / 'DONE').exists()
        e['run_id'] = run_id(c)
    assert len(records) == EXPECTED and len({e['run_id'] for e in records}) == EXPECTED
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(REPORT / 'split_audit.json', audits)
    write_json(REPORT / 'manifest.json', records)
    write_json(REPORT / 'design.json', dict(expected_runs=EXPECTED, imbalance_default='none',
        variants={k: sum(e['kind'] == k for e in records) for k in priority},
        limitations=['Follow-up motivated by review of earlier results; exploratory, no untouched holdout.',
                     'Refit runs score calibration rows that were fitted; their thresholds are in-sample and only AP/ROC-AUC are interpreted.',
                     'XGBoost monitors but never early-stops on validation; RF ignores validation; refit therefore needs no model selection.',
                     'Tuning uses validation AP only (temporal validation in S3); six trials are a light search, not an optimum.',
                     'no_G3 removes psychometric and organizational inputs; it tests these proxies, not all identity information.']))
    return records


def state(stage, records, current=None, error=None):
    completed = sum((output(e['config']) / 'DONE').exists() for e in records)
    write_json(REPORT / 'status.json', dict(stage=stage, completed=completed, expected=EXPECTED, current=current,
        error=error, updated=datetime.now(timezone.utc).isoformat(), pid=os.getpid()))


def child_run(e):
    from src.run_one import execute
    from src.sequential_r52 import runtime
    c = e['config']
    assert resolved(c['dataset'], c['protocol'], c['model'], c['imbalance'], c['seed'])['implementation_hash'] == c['implementation_hash']
    with runtime(c):
        execute(c)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--run-id'); ap.add_argument('--report-only', action='store_true')
    ap.add_argument('--bootstrap', type=int, default=1000)
    args = ap.parse_args(); REPORT.mkdir(parents=True, exist_ok=True); LOGS.mkdir(parents=True, exist_ok=True)
    if args.run_id:
        child_run(next(e for e in read(REPORT / 'manifest.json') if e['run_id'] == args.run_id)); return
    from filelock import FileLock
    with FileLock(str(LOGS / 'worker.lock'), timeout=0):
        records = []
        try:
            state('preflight', records, 'Freeze configs and audit refit partitions')
            records = read(REPORT / 'manifest.json') if (REPORT / 'manifest.json').exists() else prepare()
            if not args.report_only:
                import torch
                assert torch.cuda.is_available(), 'CUDA unavailable; no silent CPU substitution'
                for i, e in enumerate(records, 1):
                    if (output(e['config']) / 'DONE').exists(): continue
                    c = e['config']
                    title = f'{i}/{EXPECTED} {c["dataset"]}/{c["model"]}/{c["protocol"]}/seed{c["seed"]}/{e["kind"]}'
                    state('running', records, title); print('START', title, e['run_id'], flush=True)
                    env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
                    with (LOGS / (e['run_id'] + '.log')).open('a', encoding='utf-8') as log:
                        result = subprocess.run([sys.executable, '-u', '-m', 'src.bootstrap', '-m', 'src.revision_study',
                            '--run-id', e['run_id']], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                    # A native fault during interpreter teardown can follow a completed run;
                    # accept it only when DONE (written after all artefacts) exists.
                    finished = (output(c) / 'DONE').exists() and (output(c) / 'metrics.json').exists()
                    if result.returncode and not finished:
                        raise RuntimeError(f'Run {e["run_id"]} exited {result.returncode}; see logs/revision_study')
                    if result.returncode:
                        print('NOTE', e['run_id'], 'exited', result.returncode, 'after DONE; artefacts complete', flush=True)
                    print('DONE', title, flush=True)
            state('reporting', records)
            from src.revision_analysis import run as analyse
            analyse(records, args.bootstrap)
            complete = all((output(e['config']) / 'DONE').exists() for e in records)
            state('complete' if complete else 'partial', records)
        except Exception as exc:
            state('failed', records, error=str(exc)); raise


if __name__ == '__main__':
    main()
