"""Resumable, bounded r4.2 XGBoost study authorized after the full-grid shutdown.

Uses original leakage-safe splits and all user-days; never changes the full grid.
Run: myenv/Scripts/python -m src.bootstrap -m src.xgb_r42_day
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

from src.config import ROOT, write_json
from src.run_one import resolved, run_id, execute

RESULTS = 'results/xgb_r42_day'
REPORT = ROOT / 'reports/xgb_r42_day'
SEEDS = [11, 22, 33]


def experiments():
    base = dict(results=RESULTS, study='xgb_r42_day_v1', tuning_trials=0,
                bootstrap_n=200, seeds=SEEDS, models=['xgb'], datasets=['r4.2'],
                model_params=dict(n_estimators=200, max_depth=5, learning_rate=.05,
                                  max_bin=128, n_jobs=4, subsample=.8, colsample_bytree=.8))
    def make(protocol, seed=11, **changes):
        imbalance = changes.pop('imbalance', 'smote')
        fold = changes.pop('fold', 0)
        return resolved('r4.2', protocol, 'xgb', imbalance, seed, fold,
                        overrides=dict(base, **changes))
    # Get the headline random/temporal pair first, then the identity controls.
    for seed in SEEDS:
        for protocol in ['S1', 'S3', 'S2', 'S4']:
            yield make(protocol, seed)
    # Controlled paired feature and imbalance ablations, one seed each.
    for protocol in ['S1', 'S3']:
        for groups in [['G1'], ['G1', 'G2'], ['G1', 'G2', 'G3', 'G4']]:
            yield make(protocol, ablation='A1_' + '_'.join(groups), feature_groups=groups)
        for imbalance in ['none', 'class_weight']:
            yield make(protocol, imbalance=imbalance, ablation='A2_' + imbalance)
        yield make(protocol, ablation='A6_global_scaler_DIAGNOSTIC', scale_on='all')
    from src.ablation_windows import signature
    for months in [1, 3, 6]:
        yield make('S3', ablation=f'A5_months{months}', train_months=months,
                   training_window_implementation=signature())
    for gap in [0, 14]:
        yield make('S3', ablation=f'A7_gap{gap}', gap_days=gap)
    # Identical small search space/budget, different validation schemes.
    search = dict(max_depth=[3, 5, 7])
    for validation in ['random_cv', 'temporal']:
        yield make('S3', ablation='A10_' + validation, tuning_trials=3,
                   search=search, tuning_validation=validation, cv_folds=3)
    # One descriptive late rolling fold; no claim of a complete rolling study.
    yield make('S5', fold=12, ablation='rolling_last_fold')


def publish_status(configs, started, current=None, error=None):
    done = [c for c in configs if (ROOT / RESULTS / 'r4.2/runs' / run_id(c) / 'DONE').exists()]
    status = dict(study='r4.2 XGBoost reduced study', updated=datetime.now(ZoneInfo('Asia/Calcutta')).isoformat(),
                  started=started, completed=len(done), expected=len(configs), complete=len(done)==len(configs),
                  current=current, error=error, models_allowed=['xgb'], results=RESULTS)
    write_json(REPORT / 'status.json', status)
    (ROOT / 'STATE.md').write_text(
        '# STATE\n\nActive scope: XGBoost only on r4.2, reduced one-day study authorized by the user.\n'
        'Other model families wait for explicit user instruction. Original full-grid artifacts are retained.\n\n'
        f'Updated: {status["updated"]}\nCompleted: {len(done)}/{len(configs)} study runs.\n'
        f'Current: {current}\nError: {error}\n\n'
        'Resume: `myenv/Scripts/python.exe -m src.bootstrap -m src.xgb_r42_day`\n'
        'Scope: reports/xgb_r42_day/scope.md. Live status: reports/xgb_r42_day/status.json.\n'
        'Logs: logs/xgb_r42_day.stdout.log and logs/xgb_r42_day/runs/.\n', encoding='utf-8')
    return status


def run_child(path):
    cfg = json.loads(path.read_text())
    if cfg['ablation'].startswith('A5_'):
        from src.ablation_windows import runtime
        with runtime(cfg): execute(cfg)
    else:
        execute(cfg)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-config', type=str)
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    if args.run_config:
        run_child(ROOT / args.run_config)
        return
    from filelock import FileLock
    with FileLock(str(ROOT / 'logs/xgb_r42_day.lock'), timeout=0):
        configs = list(experiments())
        REPORT.mkdir(parents=True, exist_ok=True)
        write_json(REPORT / 'manifest.json', [dict(run_id=run_id(c), config=c) for c in configs])
        previous_status = REPORT / 'status.json'
        started = (json.loads(previous_status.read_text()).get('started') if previous_status.exists() else None)
        started = started or datetime.now(ZoneInfo('Asia/Calcutta')).isoformat()
        publish_status(configs, started)
        if not args.report_only:
            import torch
            if not torch.cuda.is_available(): raise RuntimeError('RTX CUDA unavailable; no CPU fallback')
            print('GPU:', torch.cuda.get_device_name(0), 'runs:', len(configs), flush=True)
            for number, cfg in enumerate(configs, 1):
                rid = run_id(cfg)
                if (ROOT / RESULTS / 'r4.2/runs' / rid / 'DONE').exists(): continue
                title = f'{number}/{len(configs)} {cfg["protocol"]} {cfg["ablation"]} seed={cfg["seed"]}'
                publish_status(configs, started, title)
                config_path = ROOT / 'configs/xgb_r42_day' / f'{rid}.json'
                write_json(config_path, cfg)
                print('START', title, rid, flush=True)
                logs = ROOT / 'logs/xgb_r42_day/runs'; logs.mkdir(parents=True, exist_ok=True)
                env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
                t0 = time.perf_counter()
                with (logs / f'{rid}.log').open('a', encoding='utf-8') as log:
                    result = subprocess.run([sys.executable, '-u', '-m', 'src.bootstrap', '-m',
                                             'src.xgb_r42_day', '--run-config', str(config_path.relative_to(ROOT))],
                                            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                if result.returncode:
                    publish_status(configs, started, title, f'exit {result.returncode}; inspect {logs / (rid + ".log")}')
                    raise RuntimeError(f'{rid} failed with {result.returncode}')
                print('DONE', rid, 'elapsed seconds', round(time.perf_counter()-t0, 1), flush=True)
                # Refresh reviewable CSVs/paper as each experiment finishes.
                from src.xgb_r42_report import report
                report(configs)
        from src.xgb_r42_report import report
        report(configs, figures=True)
        publish_status(configs, started, 'XGBoost study complete' if all(
            (ROOT / RESULTS / 'r4.2/runs' / run_id(c) / 'DONE').exists() for c in configs) else 'partial reports refreshed')


if __name__ == '__main__': main()
