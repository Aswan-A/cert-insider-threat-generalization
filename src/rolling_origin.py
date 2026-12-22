"""Rolling-origin evaluation of the tree models; CPU only, never edits earlier artefacts.

For origins at 50, 60, 70, 80 and 90% of the dates, XGBoost and RF (baseline settings) are
fitted on every user-day up to the origin and tested on the following 10% of dates after a
seven-day embargo (users shared, as in S3). No validation rows are carved out, so the models
see all training days, as in the refits. At each origin XGBoost is also refitted once per
scenario with that scenario's malicious days removed (leave one scenario out), and an
Isolation Forest is fitted to the unlabelled training rows. Seen share: fraction of malicious
test days whose insider has malicious days in the training rows.
"""
import argparse
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.config import ROOT, write_json
from src.scenario_generalization import FEATURES, entry, has, paired_ap
from src.sequential_r42_report import write_csv
from src.xgb_r42_report import table

DEST = ROOT / 'reports/rolling_origin'
ORIGINS = [0.5, 0.6, 0.7, 0.8, 0.9]
WINDOW, GAP, SEED = 0.1, 7, 11


def state(stage, **extra):
    write_json(DEST / 'status.json', dict(stage=stage, updated=datetime.now(timezone.utc).isoformat(), **extra))


def ap(y, s, m):
    return average_precision_score(y[m], s[m]) if y[m].sum() else np.nan


def resume():
    """Origins already finished (rows and every scenario's LOSO row saved) are kept and skipped."""
    if not (DEST / 'rolling_origin_loso.csv').exists(): return [], [], set()
    rows, loso = pd.read_csv(DEST / 'rolling_origin.csv'), pd.read_csv(DEST / 'rolling_origin_loso.csv')
    done = {(d, o) for (d, o), g in rows.groupby(['dataset', 'origin'])
            if len(loso[(loso.dataset == d) & (loso.origin == o)]) == len(g.scenario_mix.iloc[0].split(';'))}
    keep = lambda f: f[[(d, o) in done for d, o in zip(f.dataset, f.origin)]]
    return keep(rows).to_dict('records'), keep(loso).to_dict('records'), done


def run(n_boot, n_jobs):
    rows, loso, done = resume()
    for dataset in ['r4.2', 'r5.2']:
        xp = dict(entry(dataset, 'xgb', 'S1', 11)['config']['model_params'], n_jobs=n_jobs)
        rp = dict(entry(dataset, 'rf', 'S1', 11)['config']['model_params'], n_jobs=n_jobs)
        df = pd.read_parquet(ROOT / f'data/processed/{dataset}/user_day_features.parquet',
                             columns=['user', 'date', 'label', 'scenario_id'] + FEATURES)
        y, scen, users = df.label.to_numpy(), df.scenario_id.astype(str).to_numpy(), df.user.to_numpy()
        dates = pd.to_datetime(df.date).dt.normalize().to_numpy()
        X = np.nan_to_num(df[FEATURES].to_numpy(np.float32))
        del df
        ud = np.unique(dates)
        for origin in ORIGINS:
            if (dataset, origin) in done: continue
            cut = ud[int(len(ud) * origin) - 1]
            end = ud[min(len(ud), int(len(ud) * (origin + WINDOW))) - 1]
            fit = np.flatnonzero(dates <= cut)
            test = np.flatnonzero((dates > cut + np.timedelta64(GAP, 'D')) & (dates <= end))
            state('running', dataset=dataset, origin=origin)
            scaler = StandardScaler().fit(X[fit])
            zf = np.clip(scaler.transform(X[fit]), -10, 10).astype(np.float32)
            zt = np.clip(scaler.transform(X[test]), -10, 10).astype(np.float32)
            yf, yt, st, ut = y[fit], y[test], scen[test], users[test]
            attackers = set(users[fit][yf == 1])
            seen = np.array([u in attackers for u in ut[yt == 1]])
            scenarios = sorted({k for v in st[yt == 1] for k in v.split(';')})

            def boost(keep=slice(None)):
                m = xgb.XGBClassifier(**xp, device='cpu', tree_method='hist', eval_metric='aucpr', random_state=SEED)
                return m.fit(zf[keep], yf[keep]).predict_proba(zt)[:, 1]

            full = boost()
            forest = RandomForestClassifier(**rp, random_state=SEED).fit(zf, yf).predict_proba(zt)[:, 1]
            iso = -IsolationForest(n_estimators=200, max_samples=4096, random_state=SEED, n_jobs=n_jobs).fit(zf).score_samples(zt)
            meta = dict(dataset=dataset, origin=origin, fit_end=str(pd.Timestamp(cut).date()),
                        test_start=str(pd.Timestamp(cut + np.timedelta64(GAP + 1, 'D')).date()), test_end=str(pd.Timestamp(end).date()),
                        test_positive_days=int(yt.sum()), test_insiders=len(set(ut[yt == 1])), chance=yt.mean(),
                        seen_share=float(seen.mean()) if len(seen) else np.nan,
                        scenario_mix=';'.join(f'{k}:{int((yt * has(st, k)).sum())}' for k in scenarios))
            everyone = np.ones(len(yt), bool)
            for name, s in dict(xgb=full, rf=forest, isolation_forest=iso).items():
                rows.append(dict(**meta, model=name, ap=ap(yt, s, everyone), roc_auc=roc_auc_score(yt, s) if yt.sum() else np.nan))
            write_csv(pd.DataFrame(rows), DEST / 'rolling_origin.csv')
            for k in scenarios:
                keep = ~((yf == 1) & has(scen[fit], k))
                if (~keep).sum() == 0: continue
                held = boost(keep)
                m = (yt == 0) | has(st, k)
                loso.append(dict(dataset=dataset, origin=origin, scenario=k, test_positive_days=int(yt[m].sum()),
                                 removed_fit_positive_days=int((~keep).sum()), chance=yt[m].mean(),
                                 full_ap=ap(yt, full, m), held_out_ap=ap(yt, held, m),
                                 **paired_ap(yt[m], held[m], full[m], ut[m], n_boot, SEED + int(k))))
                write_csv(pd.DataFrame(loso), DEST / 'rolling_origin_loso.csv')
            print(dataset, origin, {r['model']: round(r['ap'], 3) for r in rows[-3:]}, flush=True)
            del zf, zt
        del X
    return pd.DataFrame(rows), pd.DataFrame(loso)


def report(rows, loso):
    wide = rows.pivot_table(index=['dataset', 'origin', 'fit_end', 'test_start', 'test_end', 'test_positive_days', 'test_insiders',
                                   'seen_share', 'scenario_mix'], columns='model', values='ap').reset_index()
    text = ('# Rolling-origin evaluation (seed 11)\n\nFit on all days up to the origin, 7-day embargo, test the next 10% of dates. '
            'AP per model; seen share = malicious test days whose insider attacked in the fit rows.\n\n' + table(wide, list(wide.columns)) +
            '\n\n## XGBoost leave one scenario out per origin\n\n' + table(loso, list(loso.columns)) +
            f'\n\nHeld-out AP {loso.held_out_ap.min():.4f}-{loso.held_out_ap.max():.4f}; full AP {loso.full_ap.min():.4f}-{loso.full_ap.max():.4f}; '
            f'intervals entirely below zero: {int((loso.ci_hi < 0).sum())} of {len(loso)}.\n')
    (DEST / 'RESULTS.md').write_text(text, encoding='utf-8')


def main():
    p = argparse.ArgumentParser(); p.add_argument('--bootstrap', type=int, default=1000); p.add_argument('--jobs', type=int, default=8)
    a = p.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    rows, loso = run(a.bootstrap, a.jobs)
    report(rows, loso)
    state('complete', rows=len(rows), loso=len(loso))


if __name__ == '__main__':
    main()
