"""Explanatory diagnostics for the protocol and release differences; read-only, CPU only.

1. Episode novelty: share of test malicious days whose insider has malicious days in the
   fitted rows, and AP on seen versus unseen episodes.
2. Per-scenario AP by model family (all test negatives plus that scenario's positives).
3. Prevalence-calibrated AP: positives and negatives reweighted so every test set has the
   same prevalence, which leaves the ROC curve unchanged.
4. Job-search drift: benign days with job-search visits per quarter, and their share among
   the highest-scored benign test days of the S3 XGBoost models.
"""
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import ROOT, write_json
from src.oneday_robustness import read, output, baseline
from src.sequential_r42_report import write_csv
from src.xgb_r42_report import table

DEST = ROOT / 'reports/mechanism_analysis'
PI0 = 0.0015
SCENARIOS = ['1', '2', '3', '4']


def has(scenarios, k):
    return np.array([k in str(v).split(';') for v in scenarios])


def calibrated_ap(y, s, pi0=PI0):
    pi = y.mean()
    return average_precision_score(y, s, sample_weight=np.where(y == 1, pi0 / pi, (1 - pi0) / (1 - pi)))


def subset_ap(y, s, m):
    return average_precision_score(y[m], s[m]) if y[m].sum() else np.nan


def records():
    runs = {e['run_id']: e for d in ['r4.2', 'r5.2'] for e in baseline(d)}
    for e in read(ROOT / 'reports/user_disjoint/manifest.json'):
        if e['config']['ablation'] in ('core', 'user_disjoint'): runs.setdefault(e['run_id'], e)
    return runs


class Splits:
    """Users with malicious days in the fitted rows of each frozen partition."""
    def __init__(self):
        self.frames, self.seen = {}, {}

    def __call__(self, c):
        key = (c['dataset'], c['protocol'], c['seed'])
        if key not in self.seen:
            folder = ROOT / c['split_root'] / c['dataset']
            if c['dataset'] not in self.frames:
                f = pd.read_parquet(ROOT / f'data/processed/{c["dataset"]}/user_day_features.parquet', columns=['unit_id', 'user', 'label'])
                assert np.array_equal(pd.read_parquet(folder / 'unit_ids.parquet').unit_id.values, f.unit_id.values)
                self.frames[c['dataset']] = f
            f = self.frames[c['dataset']]
            e = next(x for x in read(folder / f'{c["protocol"]}.json') if x['seed'] == c['seed'])
            with np.load(folder / e['indices_file']) as z: fit = z['fit'].astype(int)
            self.seen[key] = set(f.user.values[fit][f.label.values[fit] == 1])
        return self.seen[key]


def per_run(runs, splits):
    rows, scen = [], []
    for rid, e in runs.items():
        c = e['config']
        p = pd.read_parquet(output(c) / 'predictions.parquet', columns=['user', 'scenario_id', 'y_true', 'y_score'])
        y, s, u, sc = p.y_true.values.astype(int), p.y_score.values, p.user.values, p.scenario_id.astype(str).values
        neg, seen = y == 0, np.isin(u, list(splits(c)))
        meta = dict(run_id=rid, dataset=c['dataset'], model=c['model'], protocol=c['protocol'], seed=c['seed'])
        rows.append(dict(**meta, n_test=len(y), positive_days=int(y.sum()), prevalence=y.mean(), positive_users=len(set(u[y == 1])),
                         ap=average_precision_score(y, s), roc_auc=roc_auc_score(y, s), calibrated_ap=calibrated_ap(y, s),
                         seen_positive_days=int((seen & (y == 1)).sum()), unseen_positive_days=int((~seen & (y == 1)).sum()),
                         seen_ap=subset_ap(y, s, neg | (seen & (y == 1))), unseen_ap=subset_ap(y, s, neg | (~seen & (y == 1)))))
        for k in SCENARIOS:
            m = has(sc, k) & (y == 1)
            if m.sum(): scen.append(dict(**meta, scenario=k, positive_days=int(m.sum()), positive_users=len(set(u[m])),
                                         share=m.sum() / y.sum(), ap=subset_ap(y, s, neg | m)))
    return pd.DataFrame(rows), pd.DataFrame(scen)


def matched_exposure(runs, splits):
    out = []
    pick = lambda d, p, seed: next(e for e in runs.values() if e['config']['dataset'] == d and e['config']['model'] == 'xgb'
                                   and e['config']['protocol'] == p and e['config']['seed'] == seed)
    for d in ['r4.2', 'r5.2']:
        for seed in [11, 22]:
            e1, e3 = pick(d, 'S1', seed), pick(d, 'S3', seed)
            p1 = pd.read_parquet(output(e1['config']) / 'predictions.parquet', columns=['unit_id', 'user', 'y_true'])
            test3 = set(pd.read_parquet(output(e3['config']) / 'predictions.parquet', columns=['unit_id']).unit_id)
            m = p1[p1.unit_id.isin(test3) & (p1.y_true == 1)]
            out.append(dict(dataset=d, seed=seed, matched_positive_days=len(m), matched_positive_users=m.user.nunique(),
                            seen_by_s1_fit=m.user.isin(splits(e1['config'])).mean(), seen_by_s3_fit=m.user.isin(splits(e3['config'])).mean()))
    return pd.DataFrame(out)


def job_search(runs):
    drift, alarms = [], []
    for d in ['r4.2', 'r5.2']:
        f = pd.read_parquet(ROOT / f'data/processed/{d}/user_day_features.parquet', columns=['unit_id', 'date', 'label', 'http_job_search'])
        b = f[f.label == 0].assign(quarter=pd.to_datetime(f.date).dt.to_period('Q').astype(str))
        g = b.groupby('quarter').http_job_search.agg(mean='mean', share_any=lambda x: (x > 0).mean()).reset_index()
        drift.append(g.assign(dataset=d))
        for e in runs.values():
            c = e['config']
            if c['dataset'] != d or c['model'] != 'xgb' or c['protocol'] != 'S3': continue
            p = pd.read_parquet(output(c) / 'predictions.parquet', columns=['unit_id', 'y_true', 'y_score']).merge(f[['unit_id', 'http_job_search']], on='unit_id')
            neg = p[p.y_true == 0].sort_values('y_score', ascending=False)
            k = int(p.y_true.sum())
            alarms.append(dict(dataset=d, seed=c['seed'], top_k=k, benign_share_any=(neg.http_job_search > 0).mean(),
                               top_benign_share_any=(neg.head(k).http_job_search > 0).mean()))
    return pd.concat(drift)[['dataset', 'quarter', 'mean', 'share_any']], pd.DataFrame(alarms)


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    runs, splits = records(), Splits()
    assert len(runs) == 74, len(runs)
    R, S = per_run(runs, splits)
    M = matched_exposure(runs, splits)
    drift, alarms = job_search(runs)
    for frame, name in [(R, 'runs'), (S, 'scenario_ap'), (M, 'matched_exposure'), (drift, 'job_search_drift'), (alarms, 'job_search_alarms')]:
        write_csv(frame, DEST / f'{name}.csv')
    keys = ['model', 'dataset', 'protocol']
    summary = R.groupby(keys).agg(runs=('ap', 'size'), prevalence=('prevalence', 'mean'), ap=('ap', 'mean'), calibrated_ap=('calibrated_ap', 'mean'),
                                  seen_share=('seen_positive_days', 'sum'), positives=('positive_days', 'sum')).reset_index()
    summary['seen_share'] /= summary.pop('positives')
    family = S.groupby(['dataset', 'protocol', 'scenario', 'model']).ap.mean().unstack('model').reset_index()
    mix = S[S.model == 'xgb'].groupby(['dataset', 'protocol', 'scenario']).agg(share=('share', 'mean'), positive_users=('positive_users', 'mean')).reset_index()
    text = ('# Mechanism diagnostics\n\nRead-only analyses of the frozen baseline predictions (S1-S4, window 14). '
            f'Calibrated AP reweights each test set to prevalence {PI0}. Seen share: fraction of test malicious days whose '
            'insider has malicious days in the fitted rows.\n\n')
    text += '## Prevalence, calibrated AP and seen-episode share (mean over seeds)\n\n' + table(summary, list(summary.columns)) + '\n\n'
    text += '## Scenario mix of test positives (XGBoost runs)\n\n' + table(mix, list(mix.columns)) + '\n\n'
    text += '## Per-scenario AP by family (mean over seeds)\n\n' + table(family, list(family.columns)) + '\n\n'
    text += '## Matched S1/S3 rows: insiders seen by each fit\n\n' + table(M, list(M.columns)) + '\n\n'
    text += '## Benign job-search activity by quarter\n\n' + table(drift, list(drift.columns)) + '\n\n'
    text += '## Job-search share among top-scored benign S3 days\n\n' + table(alarms, list(alarms.columns)) + '\n'
    (DEST / 'RESULTS.md').write_text(text, encoding='utf-8')
    write_json(DEST / 'status.json', dict(stage='complete', runs=len(runs), updated=datetime.now(timezone.utc).isoformat()))


if __name__ == '__main__':
    main()
