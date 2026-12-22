"""Controls for the withheld-scenario analysis; never edits earlier artefacts.

countmatched (CPU): for every release, protocol (S1 seeds 11/22/33, S3 seeds 11/22) and
scenario k, XGBoost (baseline settings, CPU histogram) is fitted three ways on the frozen fit
rows: full; withheld (all malicious days of k removed, as in scenario_generalization); and
count-matched, which removes up to the same share of malicious fit days from every scenario by
dropping whole insiders in random order (an insider is skipped if it would overshoot), so the number of
removed positives matches the withheld model while scenario k stays represented. AP on k uses
all test negatives plus k's positives.

labelfree (GPU for the autoencoder): Isolation Forest, the dense autoencoder and the largest
user z-score, with the two learned scores fitted either on all unlabelled fit rows (as in the
paper) or on the benign fit rows only (every malicious fit day removed using the ground truth,
so no attack is present in training). Besides AP, recall and precision at alert budgets of
0.1% and 1% of test user-days are reported, overall and per scenario.

Both write to reports/scenario_holdout_extensions/controls/.
"""
import argparse

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.config import ROOT
from src.oneday_robustness import read
from src.scenario_generalization import FEATURES, SEEDS, entry, has, paired_ap
from src.sequential_r42_report import write_csv
from src.xgb_r42_report import table

DEST = ROOT / 'reports/scenario_holdout_extensions/controls'
Z = [f for f in FEATURES if '_past' in f and f.endswith('_z')]
BUDGETS = [0.001, 0.01]


def budget(y, s, m, b):
    """Recall and precision when the top b share of the rows in m are alerted."""
    yy, ss = y[m], s[m]
    k = max(1, int(np.ceil(b * len(yy))))
    tp = yy[np.argsort(-ss, kind='stable')[:k]].sum()
    return tp / max(1, yy.sum()), tp / k


def load(dataset):
    folder = ROOT / entry(dataset, 'xgb', 'S1', 11)['config']['split_root'] / dataset
    df = pd.read_parquet(ROOT / f'data/processed/{dataset}/user_day_features.parquet',
                         columns=['unit_id', 'user', 'label', 'scenario_id'] + FEATURES)
    assert np.array_equal(pd.read_parquet(folder / 'unit_ids.parquet').unit_id.values, df.unit_id.values)
    y, scen, users = df.label.to_numpy(), df.scenario_id.astype(str).to_numpy(), df.user.to_numpy()
    X = np.nan_to_num(df[FEATURES].to_numpy(np.float32)); Zx = np.nan_to_num(df[Z].to_numpy(np.float32))
    return folder, y, scen, users, X, Zx, sorted({k for v in scen[y == 1] for k in v.split(';')})


def matched_removal(y, scen, users, fit, k, rng):
    """Drop whole insiders from every scenario until each loses the share of positives that withholding k removes."""
    pos = fit[y[fit] == 1]
    share = has(scen[pos], k).mean()
    drop = np.zeros(len(fit), bool)
    for s in sorted({v for x in scen[pos] for v in x.split(';')}):
        rows = pos[has(scen[pos], s)]
        insiders = rng.permutation(np.unique(users[rows]))
        target, removed = share * len(rows), 0
        for u in insiders:
            hit = (users[fit] == u) & (y[fit] == 1)
            if removed + hit.sum() <= target:
                drop |= hit; removed += hit.sum()
    return ~drop


def countmatched(n_boot, n_jobs):
    DEST.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset in ['r4.2', 'r5.2']:
        cfg = entry(dataset, 'xgb', 'S1', 11)['config']
        params = dict(cfg['model_params'], n_jobs=n_jobs)
        folder, y, scen, users, X, _, scenarios = load(dataset)
        for protocol, seeds in SEEDS.items():
            entries = read(folder / f'{protocol}.json')
            for seed in seeds:
                e = next(x for x in entries if x['seed'] == seed)
                with np.load(folder / e['indices_file']) as z: fit, test = z['fit'].astype(int), z['test'].astype(int)
                scaler = StandardScaler().fit(X[fit])
                zf = np.clip(scaler.transform(X[fit]), -10, 10).astype(np.float32)
                zt = np.clip(scaler.transform(X[test]), -10, 10).astype(np.float32)
                yt, st, ut = y[test], scen[test], users[test]

                def fit_score(keep=None):
                    rows_ = slice(None) if keep is None else keep
                    m = xgb.XGBClassifier(**params, device='cpu', tree_method='hist', eval_metric='aucpr', random_state=seed)
                    return m.fit(zf[rows_], y[fit][rows_]).predict_proba(zt)[:, 1]

                full = fit_score()
                for k in scenarios:
                    m = (yt == 0) | has(st, k)
                    withheld_keep = ~((y[fit] == 1) & has(scen[fit], k))
                    matched_keep = matched_removal(y, scen, users, fit, k, np.random.RandomState(seed * 10 + int(k)))
                    held, matched = fit_score(withheld_keep), fit_score(matched_keep)
                    kfit = (y[fit] == 1) & has(scen[fit], k)
                    r = dict(dataset=dataset, protocol=protocol, seed=seed, scenario=k, fit_positive_days=int(y[fit].sum()),
                             removed_withheld=int((~withheld_keep).sum()), removed_matched=int((~matched_keep).sum()),
                             scenario_fit_days=int(kfit.sum()), scenario_fit_days_kept_matched=int((kfit & matched_keep).sum()),
                             scenario_fit_insiders_kept_matched=int(len(np.unique(users[fit][kfit & matched_keep]))),
                             test_positive_days=int(yt[m].sum()), test_positive_users=int(len(np.unique(ut[m & (yt == 1)]))),
                             chance=yt[m].mean(), full_ap=average_precision_score(yt[m], full[m]),
                             withheld_ap=average_precision_score(yt[m], held[m]), matched_ap=average_precision_score(yt[m], matched[m]))
                    r.update({f'matched_minus_withheld_{a}': b for a, b in paired_ap(yt[m], matched[m], held[m], ut[m], n_boot, seed + int(k)).items()})
                    for b in BUDGETS:
                        for name, s in [('full', full), ('withheld', held), ('matched', matched)]:
                            r[f'{name}_recall_at_{b:g}'] = budget(yt, s, m, b)[0]
                    rows.append(r); print(r, flush=True)
                    write_csv(pd.DataFrame(rows), DEST / 'count_matched.csv')
                del zf, zt
        del X
    return pd.DataFrame(rows)


def autoencoder(zf, zt, seed, device, epochs=10):
    from src.autoencoder_baseline import autoencoder as ae
    return ae(zf, zt, seed, epochs, device)


def labelfree(n_jobs):
    import torch
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    DEST.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset in ['r4.2', 'r5.2']:
        folder, y, scen, users, X, Zx, scenarios = load(dataset)
        for protocol, seeds in SEEDS.items():
            entries = read(folder / f'{protocol}.json')
            for seed in seeds:
                e = next(x for x in entries if x['seed'] == seed)
                with np.load(folder / e['indices_file']) as z: fit, test = z['fit'].astype(int), z['test'].astype(int)
                yt, st = y[test], scen[test]
                scores = {('max_user_z', 'none'): np.sort(Zx[test], axis=1)[:, -1]}
                for training, rows_ in [('all_fit_rows', fit), ('benign_fit_rows', fit[y[fit] == 0])]:
                    scaler = StandardScaler().fit(X[rows_])
                    zf = np.clip(scaler.transform(X[rows_]), -10, 10).astype(np.float32)
                    zt = np.clip(scaler.transform(X[test]), -10, 10).astype(np.float32)
                    forest = IsolationForest(n_estimators=200, max_samples=4096, random_state=seed, n_jobs=n_jobs).fit(zf)
                    scores['isolation_forest', training] = -forest.score_samples(zt)
                    print(dataset, protocol, seed, training, flush=True)
                    scores['autoencoder', training] = autoencoder(zf, zt, seed, device)
                    del zf, zt
                for (name, training), s in scores.items():
                    for scope, m in [('all', np.ones(len(yt), bool))] + [(f'scenario {k}', (yt == 0) | has(st, k)) for k in scenarios]:
                        r = dict(dataset=dataset, protocol=protocol, seed=seed, score=name, training=training, scope=scope,
                                 positives=int(yt[m].sum()), chance=yt[m].mean(), ap=average_precision_score(yt[m], s[m]),
                                 roc_auc=roc_auc_score(yt[m], s[m]))
                        for b in BUDGETS:
                            r[f'recall_at_{b:g}'], r[f'precision_at_{b:g}'] = budget(yt, s, m, b)
                        rows.append(r)
                write_csv(pd.DataFrame(rows), DEST / 'label_free.csv')
        del X, Zx
    return pd.DataFrame(rows)


def report():
    text = '# Withheld-scenario controls\n\n' + __doc__.split('\n\n', 1)[1] + '\n\n'
    if (DEST / 'count_matched.csv').exists():
        c = pd.read_csv(DEST / 'count_matched.csv')
        text += (f'## Count-matched removal ({len(c)} cases)\n\nWithheld AP {c.withheld_ap.min():.3f}-{c.withheld_ap.max():.3f}; '
                 f'count-matched AP {c.matched_ap.min():.3f}-{c.matched_ap.max():.3f}; full AP {c.full_ap.min():.3f}-{c.full_ap.max():.3f}. '
                 f'Count-matched above withheld in {int((c.matched_ap > c.withheld_ap).sum())} of {len(c)} cases; '
                 f'paired interval above zero in {int((c.matched_minus_withheld_ci_lo > 0).sum())}.\n\n')
        mean = c.groupby(['dataset', 'protocol', 'scenario'])[['removed_withheld', 'removed_matched', 'scenario_fit_days_kept_matched',
                         'full_ap', 'withheld_ap', 'matched_ap', 'withheld_recall_at_0.01', 'matched_recall_at_0.01']].mean().reset_index()
        text += table(mean, list(mean.columns)) + '\n\n'
    if (DEST / 'label_free.csv').exists():
        f = pd.read_csv(DEST / 'label_free.csv')
        mean = f.groupby(['dataset', 'protocol', 'score', 'training', 'scope'])[['positives', 'chance', 'ap', 'roc_auc', 'recall_at_0.001',
                         'precision_at_0.001', 'recall_at_0.01', 'precision_at_0.01']].mean().reset_index()
        text += '## Label-free scores (mean over seeds)\n\n' + table(mean, list(mean.columns)) + '\n'
    (DEST / 'RESULTS.md').write_text(text, encoding='utf-8')


def main():
    p = argparse.ArgumentParser(); p.add_argument('part', choices=['countmatched', 'labelfree', 'report'])
    p.add_argument('--bootstrap', type=int, default=1000); p.add_argument('--jobs', type=int, default=6)
    a = p.parse_args()
    if a.part == 'countmatched': countmatched(a.bootstrap, a.jobs)
    if a.part == 'labelfree': labelfree(a.jobs)
    report()


if __name__ == '__main__':
    main()
