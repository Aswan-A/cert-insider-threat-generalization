"""Support audit for the paired user-cluster intervals quoted in the paper (reads saved CSVs only).

The bootstrap draws test users with replacement (1,000 draws); a draw with no positive or no
negative user cannot define AP and is discarded, so each interval is conditional on the draw
containing both classes and on the fitted models. This audit reports, per family of
comparisons, the number of comparisons, the smallest number of retained draws, the smallest
number of positive test users where saved, and how many intervals exclude zero.
"""
import numpy as np
import pandas as pd

from src.config import ROOT
from src.xgb_r42_report import table

DEST = ROOT / 'reports/revision_study'


def families():
    r = pd.read_csv(ROOT / 'reports/revision_study/paired_intervals.csv'); r = r.loc[r.metric == 'pr_auc']
    p = pd.read_csv(ROOT / 'reports/paper_analysis/paired_intervals.csv'); p = p.loc[p.metric == 'pr_auc']
    yield 'matched S1 vs S3, baseline (Fig. 2)', r.loc[r.contrast == 'baseline_s1_minus_s3_matched']
    yield 'matched S1 vs S3, tree refits', r.loc[r.contrast == 'refit_s1_minus_s3_matched']
    yield 'XGBoost minus LSTM, identical rows', p.loc[p.contrast == 'xgb_minus_lstm']
    yield 'no-G3 minus baseline', r.loc[r.contrast == 'no_G3_minus_baseline']
    for name, path in [('XGBoost withheld minus full', 'reports/scenario_generalization/leave_one_scenario_out.csv'),
                       ('RF withheld minus full', 'reports/scenario_holdout_extensions/rf_leave_one_scenario_out.csv'),
                       ('rolling-origin XGBoost withheld minus full', 'reports/rolling_origin/rolling_origin_loso.csv')]:
        yield name, pd.read_csv(ROOT / path)
    j = pd.read_csv(ROOT / 'reports/scenario_generalization/job_search_ablation.csv')
    yield 'job-search removed minus full', j.loc[j.scope == 'all']
    f = ROOT / 'reports/revision_study/recurrent_refit/paired_intervals.csv'
    if f.exists():
        g = pd.read_csv(f)
        yield 'recurrent refit minus baseline', g.loc[g.contrast == 'refit_minus_baseline']
        yield 'matched S1 vs S3, recurrent refits', g.loc[g.contrast == 'refit_s1_minus_s3_matched']
    f = ROOT / 'reports/scenario_holdout_extensions/controls/count_matched.csv'
    if f.exists():
        g = pd.read_csv(f).rename(columns=lambda c: c.replace('matched_minus_withheld_', ''))
        yield 'count-matched minus withheld', g


def main():
    rows = []
    for name, f in families():
        lo, hi = f.ci_lo, f.ci_hi
        rows.append(dict(comparisons=name, n=len(f), min_valid_resamples=int(f.valid_resamples.min()),
                         median_valid_resamples=float(f.valid_resamples.median()),
                         under_900=int((f.valid_resamples < 900).sum()),
                         min_positive_users=int(f.positive_users.min()) if 'positive_users' in f else
                         (int(f.test_positive_users.min()) if 'test_positive_users' in f else np.nan),
                         below_zero=int((hi < 0).sum()), above_zero=int((lo > 0).sum()), include_zero=int(((lo <= 0) & (hi >= 0)).sum())))
    a = pd.DataFrame(rows)
    a.to_csv(DEST / 'interval_audit.csv', index=False)
    (DEST / 'INTERVAL_AUDIT.md').write_text('# Interval support audit\n\n' + __doc__.split('\n\n', 1)[1] + '\n\n' + table(a, list(a.columns)) + '\n',
                                            encoding='utf-8')
    print(a.to_string(index=False))


if __name__ == '__main__':
    main()
