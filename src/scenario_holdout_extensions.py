"""Extensions of the attack-scenario analysis; CPU only, never edits earlier artefacts.

1. RF leave-one-scenario-out: Random Forest with the baseline settings refitted on the
   frozen fit rows with one scenario's malicious days removed, against a full RF refitted
   identically, scored on the frozen test rows (same design as scenario_generalization).
2. Label-free baselines: Isolation Forest fitted on the unlabelled fit rows, and the
   largest standardized deviation from the user's own history (max G2 z). Neither sees
   labels, so every scenario is unseen by construction.
"""
import argparse
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.config import ROOT, write_json
from src.oneday_robustness import read
from src.scenario_generalization import FEATURES, SEEDS, entry, has, paired_ap
from src.sequential_r42_report import write_csv
from src.xgb_r42_report import table

DEST = ROOT / 'reports/scenario_holdout_extensions'
Z = [f for f in FEATURES if '_past' in f and f.endswith('_z')]


def state(stage, **extra):
    write_json(DEST / 'status.json', dict(stage=stage, updated=datetime.now(timezone.utc).isoformat(), **extra))


def run(n_boot, n_jobs):
    loso, label_free = [], []
    for dataset in ['r4.2', 'r5.2']:
        cfg = entry(dataset, 'rf', 'S1', 11)['config']
        params = dict(cfg['model_params'], n_jobs=n_jobs)
        folder = ROOT / cfg['split_root'] / dataset
        df = pd.read_parquet(ROOT / f'data/processed/{dataset}/user_day_features.parquet',
                             columns=['unit_id', 'user', 'label', 'scenario_id'] + FEATURES)
        assert np.array_equal(pd.read_parquet(folder / 'unit_ids.parquet').unit_id.values, df.unit_id.values)
        y, scen, users = df.label.to_numpy(), df.scenario_id.astype(str).to_numpy(), df.user.to_numpy()
        X = np.nan_to_num(df[FEATURES].to_numpy(np.float32))
        Zx = np.nan_to_num(df[Z].to_numpy(np.float32))
        scenarios = sorted({k for v in scen[y == 1] for k in v.split(';')})
        del df

        for protocol, seeds in SEEDS.items():
            entries = read(folder / f'{protocol}.json')
            for seed in seeds:
                state('running', dataset=dataset, protocol=protocol, seed=seed)
                e = next(x for x in entries if x['seed'] == seed)
                with np.load(folder / e['indices_file']) as z: fit, test = z['fit'].astype(int), z['test'].astype(int)
                scaler = StandardScaler().fit(X[fit])
                zt = np.clip(scaler.transform(X[test]), -10, 10).astype(np.float32)
                zf = np.clip(scaler.transform(X[fit]), -10, 10).astype(np.float32)
                yt, st, ut = y[test], scen[test], users[test]
                meta = dict(dataset=dataset, protocol=protocol, seed=seed)

                def rf(keep=None):
                    rows = slice(None) if keep is None else keep
                    model = RandomForestClassifier(**params, random_state=seed).fit(zf[rows], y[fit][rows])
                    return model.predict_proba(zt)[:, 1]

                full = rf()
                for k in scenarios:
                    m = (yt == 0) | has(st, k)
                    keep = ~((y[fit] == 1) & has(scen[fit], k))
                    held = rf(keep)
                    others = (yt == 0) | ((yt == 1) & ~has(st, k))
                    loso.append(dict(**meta, scenario=k, test_positive_days=int(yt[m].sum()),
                        removed_fit_positive_days=int((~keep).sum()), chance=yt[m].mean(),
                        full_ap=average_precision_score(yt[m], full[m]), held_out_ap=average_precision_score(yt[m], held[m]),
                        **paired_ap(yt[m], held[m], full[m], ut[m], n_boot, seed + int(k)),
                        other_scenarios_full_ap=average_precision_score(yt[others], full[others]),
                        other_scenarios_held_out_ap=average_precision_score(yt[others], held[others])))
                    write_csv(pd.DataFrame(loso), DEST / 'rf_leave_one_scenario_out.csv')

                forest = IsolationForest(n_estimators=200, max_samples=4096, random_state=seed, n_jobs=n_jobs).fit(zf)
                top = np.sort(Zx[test], axis=1)
                for name, s in dict(isolation_forest=-forest.score_samples(zt), max_user_z=top[:, -1]).items():
                    label_free.append(dict(**meta, score=name, scope='all', positives=int(yt.sum()), chance=yt.mean(),
                                           ap=average_precision_score(yt, s), roc_auc=roc_auc_score(yt, s)))
                    for k in scenarios:
                        m = (yt == 0) | has(st, k)
                        label_free.append(dict(**meta, score=name, scope=f'scenario {k}', positives=int(yt[m].sum()),
                                               chance=yt[m].mean(), ap=average_precision_score(yt[m], s[m]),
                                               roc_auc=roc_auc_score(yt[m], s[m])))
                write_csv(pd.DataFrame(label_free), DEST / 'label_free_baselines.csv')
                del zf, zt
        del X, Zx
    return pd.DataFrame(loso), pd.DataFrame(label_free)


def report(loso, label_free, n_boot):
    summary = loso.groupby(['dataset', 'protocol', 'scenario']).agg(test_positive_days=('test_positive_days', 'mean'),
        full_ap=('full_ap', 'mean'), held_out_ap=('held_out_ap', 'mean'), other_full=('other_scenarios_full_ap', 'mean'),
        other_held_out=('other_scenarios_held_out_ap', 'mean')).reset_index()
    lf = label_free.groupby(['dataset', 'protocol', 'score', 'scope']).agg(positives=('positives', 'mean'), chance=('chance', 'mean'),
        ap=('ap', 'mean'), roc_auc=('roc_auc', 'mean')).reset_index()
    text = ('# Scenario hold-out extensions\n\nRF leave-one-scenario-out refits against identically refitted full RF '
            f'models (CPU), and label-free baselines, on the frozen fit/test rows. Intervals: {n_boot} paired user-cluster '
            'resamples. Per-scenario AP uses all test negatives plus that scenario\'s positives.\n\n')
    text += (f'RF cases: {len(loso)}; held-out AP {loso.held_out_ap.min():.4f}-{loso.held_out_ap.max():.4f}; '
             f'full AP {loso.full_ap.min():.4f}-{loso.full_ap.max():.4f}; intervals entirely below zero: '
             f'{int((loso.ci_hi < 0).sum())} of {len(loso)}.\n\n')
    text += '## RF leave one scenario out (mean over seeds)\n\n' + table(summary, list(summary.columns)) + '\n\n'
    text += '## RF leave one scenario out (per seed)\n\n' + table(loso, ['dataset', 'protocol', 'seed', 'scenario', 'test_positive_days',
             'full_ap', 'held_out_ap', 'ci_lo', 'ci_hi', 'valid_resamples']) + '\n\n'
    text += '## Label-free baselines (mean over seeds)\n\n' + table(lf, list(lf.columns)) + '\n'
    (DEST / 'RESULTS.md').write_text(text, encoding='utf-8')


def main():
    p = argparse.ArgumentParser(); p.add_argument('--bootstrap', type=int, default=1000); p.add_argument('--jobs', type=int, default=10)
    a = p.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    loso, label_free = run(a.bootstrap, a.jobs)
    report(loso, label_free, a.bootstrap)
    state('complete', rf_cases=len(loso), label_free_rows=len(label_free))


if __name__ == '__main__':
    main()
