"""Common training/tuning/evaluation harness; DONE is written only after all artefacts."""
import argparse
import copy
import importlib
import json
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import ParameterSampler
from src.config import ROOT, load, digest, write_json, state
from src.shared import Bundle, load_table, set_seed, choose_thresholds, ranking_metrics, metrics_at, cluster_bootstrap_ci, split_audit

def resolved(dataset, protocol, model, imbalance, seed, fold=0, overrides=None):
    cfg = load(); model_cfg = load(f'configs/models/{model}.yaml')
    cfg.update(dataset=dataset, protocol=protocol, model=model, imbalance=imbalance, seed=seed, fold=fold,
        model_params=model_cfg['params'], search=model_cfg['search'], ablation='core', feature_groups=['G1', 'G2', 'G3'])
    cfg.update(overrides or {})
    import hashlib
    source_files = [ROOT / 'Code/Common/common.py', ROOT / 'src/shared.py', ROOT / 'src/run_one.py',
        ROOT / f'src/models/{model}.py']
    if model in ['lstm', 'gru', 'lstm_rf', 'lstm_ae']: source_files.append(ROOT / 'src/models/recurrent.py')
    cfg['implementation_hash'] = hashlib.sha256(b''.join(p.read_bytes() for p in source_files)).hexdigest()
    manifest = ROOT / cfg['processed'] / dataset / 'data_manifest.json'
    if manifest.exists(): cfg['dataset_fingerprint'] = json.loads(manifest.read_text())['feature_table_sha256']
    return cfg

def run_id(cfg):
    return digest(cfg)[:12]

def save_model(model, cfg, out):
    if getattr(model, 'constant_fallback', False): joblib.dump(model, out / 'constant_diagnostic.joblib')
    elif cfg['model'] == 'xgb': model.save_model(str(out / 'model.ubj'))
    elif cfg['model'] == 'rf': joblib.dump(model, out / 'model.joblib', compress=3)
    else:
        import torch
        if cfg['model'] == 'lstm_rf':
            torch.save(model['encoder'].state_dict(), out / 'encoder.pt'); joblib.dump(model['forest'], out / 'forest.joblib', compress=3)
        else: torch.save(model.state_dict(), out / 'model.pt')

def execute(cfg, resume=True):
    out = ROOT / cfg['results'] / cfg['dataset'] / cfg.get('output_group', 'runs') / run_id(cfg)
    if resume and (out / 'DONE').exists(): return out.name
    from src.resources import MemoryMonitor
    with MemoryMonitor() as monitor:
        rid = _execute_core(cfg, resume)
    metrics = json.loads((out / 'metrics.json').read_text())
    metrics.update(sampled_peak_process_rss_bytes=monitor.rss, sampled_peak_device_used_bytes=monitor.gpu,
        memory_sampling_seconds=.2, device_memory_scope='total device use, including display/other applications')
    write_json(out / 'metrics.json', metrics)
    (out / 'DONE').touch()
    # Completed trial checkpoints are scratch; final epoch checkpoint and fitted
    # model remain resumable/reviewable. Only delete specifically owned filenames.
    ckpt_root = (out / 'ckpt').resolve()
    if ckpt_root.exists():
        for trial in ckpt_root.glob('trial_*'):
            if trial.resolve().parent != ckpt_root or not trial.name.removeprefix('trial_').isdigit(): continue
            for filename in ['latest.pt', 'latest.tmp']:
                child = trial / filename
                if child.is_file(): child.unlink()
            if not any(trial.iterdir()): trial.rmdir()
    state('S10', f'completed {rid}: {cfg["dataset"]}/{cfg["protocol"]}/{cfg["model"]}/{cfg["imbalance"]}/{cfg["seed"]}', 'continue grid --resume')
    return rid

def _execute_core(cfg, resume=True):
    rid = run_id(cfg); out = ROOT / cfg['results'] / cfg['dataset'] / cfg.get('output_group', 'runs') / rid
    if resume and (out / 'DONE').exists(): return rid
    import shutil
    if shutil.disk_usage(ROOT).free < 2 * 1024**3:
        raise OSError('Less than 2 GB free output space; stopped before disk exhaustion')
    out.mkdir(parents=True, exist_ok=True); write_json(out / 'config.json', cfg)
    set_seed(cfg['seed'])
    df, feats = load_table(ROOT / cfg['processed'] / cfg['dataset'] / 'user_day_features.parquet')
    groups = json.loads((ROOT / cfg['processed'] / cfg['dataset'] / 'feature_groups.json').read_text())
    if cfg.get('feature_groups'): feats = [f for f in feats if groups[f] in cfg['feature_groups']]
    entries = json.loads((ROOT / 'splits' / cfg['dataset'] / f'{cfg["protocol"]}.json').read_text())
    split = next(v for v in entries if v['seed'] == cfg['seed'] and v['fold'] == cfg['fold'])
    lookup = pd.Series(np.arange(len(df)), index=df.unit_id)
    if 'indices_file' in split:
        directory = ROOT / 'splits' / cfg['dataset']
        order = pd.read_parquet(directory / split['unit_ids_file']).unit_id
        if not np.array_equal(order.values, df.unit_id.values): raise AssertionError('Saved split unit order differs from input table')
        with np.load(directory / split['indices_file']) as indices:
            fit, val, test, vr, vt = [indices[k].astype('int64') for k in ['fit', 'val', 'test', 'val_random', 'val_temporal']]
    else:
        fit, val, test = [lookup.loc[split[k]].to_numpy() for k in ['fit', 'val', 'test']]
        vr, vt = [lookup.loc[split[k]].to_numpy() for k in ['val_random', 'val_temporal']]
    if cfg['ablation'].startswith('A7_'):
        from src.shared import make_split, make_val, check_split_integrity
        from src.make_splits import validation
        train, test = make_split(df, cfg['protocol'], cfg['seed'], cfg['train_frac'], cfg['gap_days'])
        fit, val = validation(df, train, cfg['protocol'], cfg['seed'], cfg)
        _, vr = make_val(df, train, 'random', cfg['seed'], cfg['val_frac'], cfg['gap_days'])
        _, vt = make_val(df, train, 'temporal', cfg['seed'], cfg['val_frac'], cfg['gap_days'])
        fit = np.setdiff1d(fit, np.union1d(vr, vt))
        check_split_integrity(df, cfg['protocol'], fit, test, cfg['gap_days'])
        write_json(out / 'ablation_split.json', {k: df.unit_id.iloc[ix].tolist() for k, ix in [('fit', fit), ('val', val), ('test', test)]})
    if cfg.get('tuning_validation') == 'random': val = vr
    if cfg.get('tuning_validation') == 'temporal': val = vt
    if cfg.get('smoke'):
        rng = np.random.RandomState(cfg['seed'])
        positive = fit[df.label.iloc[fit].values == 1]; negative = fit[df.label.iloc[fit].values == 0]
        fit = np.sort(np.r_[rng.choice(positive, min(100, len(positive)), replace=False),
                            rng.choice(negative, min(1900, len(negative)), replace=False)])
        def small_calibration(indices):
            pos = indices[df.label.iloc[indices].values == 1]; neg = indices[df.label.iloc[indices].values == 0]
            return np.sort(np.r_[pos[:100], neg[:900]])
        val, test, vr, vt = map(small_calibration, [val, test, vr, vt])
    if cfg.get('train_months'):
        fit = fit[df.date.iloc[fit] > df.date.iloc[fit].max() - pd.DateOffset(months=cfg['train_months'])]
    degenerate = (df.label.iloc[fit] == 0).sum() == 0 if cfg['model'] == 'lstm_ae' else len(np.unique(df.label.iloc[fit])) != 2
    bundle = Bundle(df, feats, fit, val, test, scale_on=cfg.get('scale_on', 'train'))
    bundle.sequence_unit = cfg.get('sequence_unit', 'day')
    # Single-class validation cannot support meaningful AP tuning.
    module = importlib.import_module(f'src.models.{cfg["model"]}')
    t0 = time.perf_counter(); best_score = -np.inf; best = cfg['model_params']; trials = []
    tune_path = out / 'tuning.json'
    progress_path = out / 'tuning_progress.json'
    if tune_path.exists():
        tuned = json.loads(tune_path.read_text()); best, trials = tuned['best_params'], tuned['trials']
    elif not degenerate and cfg['tuning_trials'] > 0 and len(np.unique(bundle.y[val])) == 2:
        if progress_path.exists():
            progress = json.loads(progress_path.read_text())
            trials, best, best_score = progress['trials'], progress['best_params'], progress['best_score']
        for trial, params in enumerate(ParameterSampler(cfg['search'], n_iter=cfg['tuning_trials'], random_state=cfg['seed'])):
            if trial < len(trials): continue
            trial_cfg = copy.deepcopy(cfg); trial_cfg['model_params'].update(params)
            set_seed(cfg['seed'])
            if cfg.get('tuning_validation') == 'random_cv':
                from sklearn.model_selection import StratifiedKFold
                folds = min(cfg.get('cv_folds', 3), int((bundle.y[fit] == 1).sum()), int((bundle.y[fit] == 0).sum()))
                if folds < 2: raise ValueError('Random CV ablation needs at least two training examples per class')
                fold_scores = []
                for number, (a, b) in enumerate(StratifiedKFold(folds, shuffle=True, random_state=cfg['seed']).split(fit, bundle.y[fit])):
                    cv_bundle = Bundle(df, feats, fit[a], fit[b], test, scale_on='train')
                    cv_bundle.sequence_unit = cfg.get('sequence_unit', 'day')
                    set_seed(cfg['seed'])
                    model, predict = module.fit(cv_bundle, trial_cfg, out / 'ckpt' / f'trial_{trial}' / f'fold_{number}')
                    fold_scores.append(float(average_precision_score(cv_bundle.y[fit[b]], predict(fit[b]))))
                    del model, predict, cv_bundle
                score = float(np.mean(fold_scores))
            else:
                model, predict = module.fit(bundle, trial_cfg, out / 'ckpt' / f'trial_{trial}')
                score = float(average_precision_score(bundle.y[val], predict(val)))
                del model, predict
                fold_scores = None
            trials.append(dict(trial=trial, params=trial_cfg['model_params'], val_pr_auc=score, cv_fold_scores=fold_scores))
            if score > best_score: best_score, best = score, copy.deepcopy(trial_cfg['model_params'])
            write_json(progress_path, dict(trials=trials, best_params=best, best_score=best_score))
            import gc; gc.collect()
            if cfg['model'] not in ['rf', 'xgb']:
                import torch; torch.cuda.empty_cache()
            print(f'{rid} trial {trial + 1}/{cfg["tuning_trials"]}: AP={score:.5f}', flush=True)
        write_json(tune_path, dict(best_params=best, trials=trials))
    cfg = copy.deepcopy(cfg); cfg['model_params'] = best
    from src.config import marker
    tuned_path = ROOT / 'configs/tuned' / cfg['dataset'] / f'{cfg["model"]}_{cfg["protocol"]}_{rid}.json'
    write_json(tuned_path, dict(best_params=best, tuning_trials_completed=len(trials),
        validation_two_classes=len(np.unique(bundle.y[val])) == 2, selection_metric='validation average precision', run_id=rid))
    set_seed(cfg['seed'])
    if degenerate:
        from sklearn.dummy import DummyClassifier
        constant = int(bundle.y[fit][0])
        model = DummyClassifier(strategy='constant', constant=constant).fit(np.zeros((1, 1)), [constant])
        model.constant_fallback = True
        predict = lambda idx: np.full(len(idx), constant, dtype=float)
    else:
        model, predict = module.fit(bundle, cfg, out / 'ckpt' / 'final')
    train_s = time.perf_counter() - t0; t1 = time.perf_counter()
    st = np.asarray(predict(test), dtype='float32'); infer_s = time.perf_counter() - t1
    sv = np.asarray(predict(val), dtype='float32')
    thresholds = choose_thresholds(bundle.y[val], sv)
    sr, stemporal = np.asarray(predict(vr), dtype='float32'), np.asarray(predict(vt), dtype='float32')
    random_thresholds = choose_thresholds(bundle.y[vr], sr)
    temporal_thresholds = choose_thresholds(bundle.y[vt], stemporal)
    users, dates = df.user.iloc[test].values, df.date.iloc[test].values
    known = set(df.loc[df.insider_flag == 1, 'user']) if 'insider_flag' in df else None
    policy_metrics = {name: metrics_at(bundle.y[test], st, thr, users, dates, insider_users=known)
        for name, thr in {**{k: v for k, v in thresholds.items() if k != 'fallback'}, 'fixed_0.5': 0.5}.items()}
    oracle = choose_thresholds(bundle.y[test], st)['val_f1']
    policy_metrics['oracle_diagnostic_only'] = metrics_at(bundle.y[test], st, oracle, users, dates, insider_users=known)
    policy_thresholds = {'T0': 0.5, 'T1': random_thresholds['val_f1'], 'T2': temporal_thresholds['val_f1'],
        'T3_fpr1': temporal_thresholds['val_fpr1'], 'T3_fpr0.1': temporal_thresholds['val_fpr0.1'], 'T4_oracle': oracle}
    policy_metrics.update({k: metrics_at(bundle.y[test], st, t, users, dates, insider_users=known) for k, t in policy_thresholds.items()})
    metrics = ranking_metrics(bundle.y[test], st)
    headline = 'T2' if cfg['protocol'] in ['S3', 'S4', 'S5'] else 'T1'
    metrics.update(policy_metrics[headline])
    audit = {k: split_audit(df, ix) for k, ix in [('train', fit), ('val', val), ('test', test)]}
    underpowered = degenerate or audit['test']['n_pos'] < 10 or audit['test']['n_insiders'] < 3
    if len(test):
        from src.evaluation import cluster_intervals
        intervals = cluster_intervals(bundle.y[test], st, users, dates, policy_thresholds[headline], cfg['bootstrap_n'], cfg['seed'],
            df.insider_flag.iloc[test].values if 'insider_flag' in df else None)
        lo, hi = intervals.get('pr_auc', {}).get('lo', np.nan), intervals.get('pr_auc', {}).get('hi', np.nan)
    else: intervals, lo, hi = {}, np.nan, np.nan
    metrics.update(pr_auc_ci_lo=lo, pr_auc_ci_hi=hi, underpowered=underpowered,
        n_test_users=audit['test']['n_users'], n_test_insiders=audit['test']['n_insiders'], train_s=train_s,
        infer_s_per_1k=infer_s / max(1, len(test)) * 1000, policies=policy_metrics, thresholds=policy_thresholds, audit=audit,
        headline_policy=headline, calibration_fallbacks={'T1': random_thresholds['fallback'], 'T2': temporal_thresholds['fallback']})
    metrics['fpr_calibration_negative_count'] = int((bundle.y[vt] == 0).sum())
    metrics['fpr_calibration_fallback'] = metrics['fpr_calibration_negative_count'] == 0
    metrics.update(training_degenerate=degenerate, training_status='single-class constant diagnostic; family cannot be trained' if degenerate else 'trained',
        tuning_trials_completed=len(trials), random_calibration_n=len(vr), temporal_calibration_n=len(vt))
    metrics['cluster_bootstrap_intervals'] = intervals
    metrics['score_type'] = 'reconstruction MSE; benign-only training, labelled validation selection' if cfg['model'] == 'lstm_ae' else 'binary class probability'
    metrics['alerts_per_1000_user_days'] = (policy_metrics[headline]['tp'] + policy_metrics[headline]['fp']) / max(1, len(test)) * 1000
    # Operational latency on malicious days (left censored at test start).
    latency, observed_latency, delay_rows = [], [], []
    for u in np.unique(users[bundle.y[test] == 1]):
        if known is not None and u not in known: continue
        positive = (users == u) & (bundle.y[test] == 1)
        detected = positive & (st >= policy_thresholds[headline])
        true_start = df.loc[(df.user == u) & (df.label == 1), 'date'].min()
        detection_date = pd.Timestamp(dates[detected].min()) if detected.any() else pd.NaT
        delay = int((detection_date - true_start).days) if detected.any() else None
        if detected.any():
            latency.append(delay)
            observed_latency.append(int((dates[detected].min() - dates[positive].min()) / np.timedelta64(1, 'D')))
        delay_rows.append(dict(user=u, first_malicious_day=true_start, first_test_malicious_day=pd.Timestamp(dates[positive].min()),
            first_detection_day=detection_date, days_to_first_detection=delay,
            left_censored=bool(true_start < pd.Timestamp(dates.min())), undetected=not bool(detected.any())))
    metrics['mean_days_to_first_detection'] = float(np.mean(latency)) if latency else None
    metrics['mean_days_from_test_observed_malicious_start'] = float(np.mean(observed_latency)) if observed_latency else None
    metrics['latency_censoring'] = 'global first malicious day; per-user left censoring flagged; undetected users excluded from conditional mean and included in user recall'
    pd.DataFrame(delay_rows, columns=['user', 'first_malicious_day', 'first_test_malicious_day', 'first_detection_day',
        'days_to_first_detection', 'left_censored', 'undetected']).to_parquet(out / 'detection_delays.parquet', index=False)
    import psutil
    metrics['process_rss_bytes_at_evaluation'] = psutil.Process().memory_info().rss
    import torch
    metrics['torch_peak_allocated_gpu_bytes'] = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
    metrics['gpu_memory_scope'] = 'PyTorch allocator peak; excludes XGBoost allocations'
    metrics['infinite_threshold_policies'] = [name for name, value in policy_thresholds.items() if np.isinf(value)]
    pred = df.iloc[test][['unit_id', 'user', 'date', 'scenario_id']].copy()
    pred['y_true'], pred['y_score'], pred['fold'] = bundle.y[test].astype('int8'), st.astype('float32'), cfg['fold']
    pred.to_parquet(out / 'predictions.parquet', index=False)
    vp = df.iloc[val][['unit_id', 'user', 'date']].copy(); vp['y_true'], vp['y_score'] = bundle.y[val].astype('int8'), sv.astype('float32')
    vp.to_parquet(out / 'validation_predictions.parquet', index=False)
    for name, idx, score in [('random', vr, sr), ('temporal', vt, stemporal)]:
        calibration = df.iloc[idx][['unit_id', 'user', 'date']].copy()
        calibration['y_true'], calibration['y_score'] = bundle.y[idx].astype('int8'), score.astype('float32')
        calibration.to_parquet(out / f'calibration_{name}_predictions.parquet', index=False)
    joblib.dump(dict(scaler=bundle.scaler, features=feats), out / 'preprocessing.joblib')
    save_model(model, cfg, out); write_json(out / 'metrics.json', metrics); write_json(out / 'best_params.json', best)
    from importlib.metadata import version as lib_version
    import platform
    env = {'python': platform.python_version(), 'libraries': {n: lib_version(n) for n in ['numpy', 'pandas', 'scikit-learn', 'xgboost', 'torch', 'imbalanced-learn']}}
    import torch
    env.update(cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    write_json(ROOT / cfg['results'] / cfg['dataset'] / 'env.json', env)
    return rid

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--dataset', default='r4.2'); ap.add_argument('--protocol', default='S1')
    ap.add_argument('--model', required=True, choices=['rf', 'xgb', 'lstm', 'gru', 'lstm_rf'])
    ap.add_argument('--imbalance', default='smote'); ap.add_argument('--seed', type=int, default=11); ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--trials', type=int); ap.add_argument('--smoke', action='store_true'); args = ap.parse_args()
    cfg = resolved(args.dataset, args.protocol, args.model, args.imbalance, args.seed, args.fold,
        {'tuning_trials': args.trials} if args.trials is not None else None)
    if args.smoke:
        cfg.update(smoke=True, output_group='smoke', ablation='smoke', epochs=2, tuning_trials=0, bootstrap_n=20)
        cfg['hybrid_rf'] = dict(cfg['hybrid_rf'], n_estimators=10)
        if args.model in ['rf', 'xgb']: cfg['model_params']['n_estimators'] = 10
    print(execute(cfg))
