"""Attack-scenario generalization analyses; CPU only, never edits earlier artefacts.

1. Scenario composition of the malicious user-days in each release.
2. Leave-one-scenario-out (LOSO): XGBoost refitted on the frozen fit rows with one
   scenario's malicious days removed, scored on the frozen test rows.
3. Job-search ablation: the same refit without the http_job_search feature family.
4. Cross-release transfer: saved baseline models scored on the other release's
   S3 test rows with their own fitted scalers.

Every refit contrast is against a full-feature model refitted here with identical
settings (CPU histogram), so each comparison changes one factor. Per-scenario AP
uses all test negatives plus that scenario's positives.
"""
import argparse
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.config import ROOT, write_json
from src.oneday_robustness import read, output, baseline
from src.paper_analysis import WeightedScores
from src.sequential_r42_report import write_csv
from src.xgb_r42_report import table

DEST = ROOT / 'reports/scenario_generalization'
FEATURES = read(ROOT / 'reports/sequential_r52/feature_schema.json')['features']
JOB = [f for f in FEATURES if f == 'http_job_search' or f.startswith('http_job_search_past')]
SEEDS = {'S1': [11, 22, 33], 'S3': [11, 22]}


def state(stage, **extra):
    write_json(DEST / 'status.json', dict(stage=stage, updated=datetime.now(timezone.utc).isoformat(), **extra))


def has(scenarios, k):
    return np.array([k in str(v).split(';') for v in scenarios])


def entry(dataset, model, protocol, seed):
    return next(e for e in baseline(dataset) if e['config']['model'] == model
                and e['config']['protocol'] == protocol and e['config']['seed'] == seed)


def paired_ap(y, a, b, users, n_boot, seed):
    """AP(a) - AP(b) with a user-cluster bootstrap applied identically to both."""
    codes, uniq = pd.factorize(users)
    sa, sb = WeightedScores(y, a, codes, .5), WeightedScores(y, b, codes, .5)
    rng = np.random.RandomState(seed); draws = []
    for _ in range(n_boot):
        counts = np.bincount(rng.randint(0, len(uniq), len(uniq)), minlength=len(uniq))
        x, z = sa.calculate(counts), sb.calculate(counts)
        if x is not None and z is not None: draws.append(x[0] - z[0])
    lo, hi = np.quantile(draws, [.025, .975]) if draws else (np.nan, np.nan)
    return dict(ci_lo=lo, ci_hi=hi, valid_resamples=len(draws))


def composition():
    rows = []
    for dataset in ['r4.2', 'r5.2']:
        labels = pd.read_parquet(ROOT / f'data/processed/{dataset}/labels.parquet')
        labels['scenario'] = labels.scenario_id.astype(str).str.split(';').str[0]
        per = labels.groupby(['scenario', 'user']).size()
        for scenario, g in per.groupby('scenario'):
            rows.append(dict(dataset=dataset, scenario=scenario, insiders=len(g), median_days=float(g.median()),
                             max_days=int(g.max()), malicious_days=int(g.sum()), share=g.sum() / per.sum()))
    return pd.DataFrame(rows)


def refits(n_boot):
    contrasts, losos = [], []
    for dataset in ['r4.2', 'r5.2']:
        cfg = entry(dataset, 'xgb', 'S1', 11)['config']
        params = dict(cfg['model_params'], n_jobs=2)
        folder = ROOT / cfg['split_root'] / dataset
        df = pd.read_parquet(ROOT / f'data/processed/{dataset}/user_day_features.parquet',
                             columns=['unit_id', 'user', 'label', 'scenario_id'] + FEATURES)
        assert np.array_equal(pd.read_parquet(folder / 'unit_ids.parquet').unit_id.values, df.unit_id.values)
        y, scen, users = df.label.to_numpy(), df.scenario_id.astype(str).to_numpy(), df.user.to_numpy()
        full_X = np.nan_to_num(df[FEATURES].to_numpy(np.float32))
        nojob_X = np.nan_to_num(df[[f for f in FEATURES if f not in JOB]].to_numpy(np.float32))
        scenarios = sorted({k for v in scen[y == 1] for k in v.split(';')})

        def fit_score(X, fit, test, seed, keep=None):
            rows = fit if keep is None else fit[keep]
            scaler = StandardScaler().fit(X[rows])
            z = lambda idx: np.clip(scaler.transform(X[idx]), -10, 10).astype(np.float32)
            model = xgb.XGBClassifier(**params, device='cpu', tree_method='hist', eval_metric='aucpr',
                                      random_state=seed).fit(z(rows), y[rows])
            return model.predict_proba(z(test))[:, 1]

        for protocol, seeds in SEEDS.items():
            entries = read(folder / f'{protocol}.json')
            for seed in seeds:
                state('refits', dataset=dataset, protocol=protocol, seed=seed)
                e = next(x for x in entries if x['seed'] == seed)
                with np.load(folder / e['indices_file']) as z: fit, test = z['fit'].astype(int), z['test'].astype(int)
                yt, st, ut = y[test], scen[test], users[test]
                full = fit_score(full_X, fit, test, seed)
                nojob = fit_score(nojob_X, fit, test, seed)
                meta = dict(dataset=dataset, protocol=protocol, seed=seed)
                contrasts.append(dict(**meta, scope='all', full_ap=average_precision_score(yt, full),
                    variant_ap=average_precision_score(yt, nojob), **paired_ap(yt, nojob, full, ut, n_boot, seed)))
                for k in scenarios:
                    m = (yt == 0) | has(st, k)
                    contrasts.append(dict(**meta, scope=f'scenario {k}', positives=int(yt[m].sum()),
                        full_ap=average_precision_score(yt[m], full[m]), variant_ap=average_precision_score(yt[m], nojob[m])))
                    keep = ~((y[fit] == 1) & has(scen[fit], k))
                    held = fit_score(full_X, fit, test, seed, keep)
                    others = (yt == 0) | ((yt == 1) & ~has(st, k))
                    losos.append(dict(**meta, scenario=k, test_positive_days=int(yt[m].sum()),
                        removed_fit_positive_days=int((~keep).sum()), chance=yt[m].mean(),
                        full_ap=average_precision_score(yt[m], full[m]), held_out_ap=average_precision_score(yt[m], held[m]),
                        **paired_ap(yt[m], held[m], full[m], ut[m], n_boot, seed + int(k)),
                        other_scenarios_full_ap=average_precision_score(yt[others], full[others]),
                        other_scenarios_held_out_ap=average_precision_score(yt[others], held[others])))
                write_csv(pd.DataFrame(contrasts), DEST / 'job_search_ablation.csv')
                write_csv(pd.DataFrame(losos), DEST / 'leave_one_scenario_out.csv')
        del df, full_X, nojob_X
    return pd.DataFrame(contrasts), pd.DataFrame(losos)


def transfer():
    tables = {d: pd.read_parquet(ROOT / f'data/processed/{d}/user_day_features.parquet',
                                 columns=['unit_id', 'label', 'scenario_id'] + FEATURES) for d in ['r4.2', 'r5.2']}

    def score(e, frame):
        out = output(e['config']); prep = joblib.load(out / 'preprocessing.joblib')
        X = np.clip(prep['scaler'].transform(np.nan_to_num(frame[prep['features']].to_numpy(np.float32))), -10, 10)
        b = xgb.Booster(); b.load_model(str(out / 'model.ubj')); b.set_param({'device': 'cpu', 'nthread': 2})
        return b.predict(xgb.DMatrix(X.astype(np.float32)))

    rows, recall = [], []
    for target, source in [('r5.2', 'r4.2'), ('r4.2', 'r5.2')]:
        own = entry(target, 'xgb', 'S3', 11)
        pred = pd.read_parquet(output(own['config']) / 'predictions.parquet')
        frame = tables[target].set_index('unit_id').loc[pred.unit_id].reset_index()
        y, sc = frame.label.to_numpy(), frame.scenario_id.astype(str).to_numpy()
        mine = score(own, frame)
        assert np.allclose(mine, pred.y_score.to_numpy(), atol=1e-5), 'Re-scoring differs from saved predictions'
        models = [('own S3', own)] + [(f'{source} {p}', entry(source, 'xgb', p, s)) for p, seeds in SEEDS.items() for s in seeds]
        for name, e in models:
            s = mine if name == 'own S3' else score(e, frame)
            negative = np.sort(s[y == 0])[::-1]; hit = s > negative[int(np.floor(1e-3 * len(negative)))]
            rows.append(dict(target=target, model=name, seed=e['config']['seed'], ap=average_precision_score(y, s),
                             roc_auc=roc_auc_score(y, s), recall_at_fpr_0_1pct=hit[y == 1].mean(), positive_days=int(y.sum())))
            for k in sorted({k for v in sc[y == 1] for k in v.split(';')}):
                p = (y == 1) & has(sc, k)
                recall.append(dict(target=target, model=name, seed=e['config']['seed'], scenario=k,
                                   positive_days=int(p.sum()), recall_at_fpr_0_1pct=hit[p].mean()))
    return pd.DataFrame(rows), pd.DataFrame(recall)


def report(comp, job, loso, moved, recall, n_boot):
    text = '# Attack-scenario generalization\n\n'
    text += ('CPU-only analyses; no earlier artefact is modified. Refit contrasts compare two XGBoost models refitted here with '
             'the frozen baseline settings on the frozen fit/test rows, differing in one factor. Per-scenario AP uses all '
             f'test negatives plus that scenario\'s positives. Intervals: {n_boot} paired user-cluster resamples, conditional '
             'on the fitted models, unadjusted for multiplicity.\n\n')
    text += '## Scenario composition\n\n' + table(comp, list(comp.columns)) + '\n\n'
    summary = loso.groupby(['dataset', 'protocol', 'scenario']).agg(test_positive_days=('test_positive_days', 'mean'),
        chance=('chance', 'mean'), full_ap=('full_ap', 'mean'), held_out_ap=('held_out_ap', 'mean'),
        held_out_ap_max=('held_out_ap', 'max'), other_full=('other_scenarios_full_ap', 'mean'),
        other_held_out=('other_scenarios_held_out_ap', 'mean'), seeds=('seed', 'size')).reset_index()
    text += '## Leave one scenario out (mean over seeds)\n\n' + table(summary, list(summary.columns)) + '\n\n'
    text += '## Leave one scenario out (per seed)\n\n' + table(loso, ['dataset', 'protocol', 'seed', 'scenario', 'test_positive_days',
        'full_ap', 'held_out_ap', 'ci_lo', 'ci_hi', 'valid_resamples']) + '\n\n'
    overall = job.loc[job.scope == 'all']
    text += '## Job-search ablation (overall AP)\n\n' + table(overall, ['dataset', 'protocol', 'seed', 'full_ap', 'variant_ap',
        'ci_lo', 'ci_hi', 'valid_resamples']) + '\n\n'
    text += '## Cross-release transfer onto the target S3 test rows\n\n' + table(moved, list(moved.columns)) + '\n\n'
    pivot = recall.groupby(['target', 'model', 'scenario']).recall_at_fpr_0_1pct.mean().unstack('scenario').reset_index()
    text += '## Transfer recall at 0.1% test FPR, by scenario (ranking diagnostic)\n\n' + table(pivot, list(pivot.columns)) + '\n\n'
    text += ('Reproduce: `myenv/Scripts/python.exe -m src.bootstrap -m src.scenario_generalization`. Refitting on CPU gives '
             'scores close to, but not identical with, the GPU baselines; all refit contrasts are CPU against CPU.\n')
    (DEST / 'RESULTS.md').write_text(text, encoding='utf-8')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--bootstrap', type=int, default=1000); args = ap.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    try:
        state('composition'); comp = composition(); write_csv(comp, DEST / 'composition.csv')
        state('transfer'); moved, recall = transfer()
        write_csv(moved, DEST / 'transfer.csv'); write_csv(recall, DEST / 'transfer_scenario_recall.csv')
        job, loso = refits(args.bootstrap)
        report(comp, job, loso, moved, recall, args.bootstrap)
        write_json(DEST / 'verification.json', dict(passed=True, refits=int(len(job.loc[job.scope == 'all']) * 2 + len(loso)),
            transfer_rescoring_check='saved target predictions reproduced within 1e-5', bootstrap_resamples=args.bootstrap,
            models_modified=0, device='cpu', xgboost=xgb.__version__))
        state('complete')
    except Exception as exc:
        state('failed', error=str(exc)); raise


if __name__ == '__main__':
    main()
