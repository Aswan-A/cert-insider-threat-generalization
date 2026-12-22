"""Verification and paired analyses for the revision study; trains nothing.

Adds a matched-cohort random-versus-chronological comparison: S1 and S3 models
scored on the identical S1-test rows that fall inside the S3 test period.
"""
import hashlib
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import ROOT, write_json
from src.oneday_robustness import read, output, baseline
from src.paper_analysis import paired, threshold, self_check, load
from src.sequential_r42_report import write_csv
from src.xgb_r42_report import table

DEST = ROOT / 'reports/revision_study'
FAMILIES = ['xgb', 'rf', 'lstm', 'gru', 'lstm_rf']


def earlier():
    records = {}
    for dataset in ['r4.2', 'r5.2']:
        for e in baseline(dataset): records[e['run_id']] = dict(e, kind='baseline')
    for path in ['reports/oneday_robustness/manifest.json', 'reports/user_disjoint/manifest.json']:
        for e in read(ROOT / path): records.setdefault(e['run_id'], e)
    assert len(records) == 97
    return records


def digest(records):
    return {e['run_id']: hashlib.sha256((output(e['config']) / 'predictions.parquet').read_bytes()).hexdigest()
            for e in records}


def verify(records, old):
    rows, features = [], read(ROOT / 'reports/sequential_r52/feature_schema.json')['features']
    for e in records:
        c = e['config']; out = output(c)
        if not (out / 'DONE').exists(): continue
        p, m = load(e); y, s = p.y_true.values, p.y_score.values
        assert np.isclose(m['pr_auc'], average_precision_score(y, s), rtol=1e-7, atol=1e-9), e['run_id']
        assert np.isclose(m['roc_auc'], roc_auc_score(y, s), rtol=1e-7, atol=1e-9), e['run_id']
        groups = read(ROOT / c['processed'] / c['dataset'] / 'feature_groups.json')
        expected = [f for f in features if groups[f] in c['feature_groups']]
        assert joblib.load(out / 'preprocessing.joblib')['features'] == expected
        b, bm = load(old[e['baseline']])
        assert np.array_equal(p.unit_id.values, b.unit_id.values), 'Variant test rows differ from baseline'
        row = dict(dataset=c['dataset'], model=c['model'], protocol=c['protocol'], seed=c['seed'], kind=e['kind'],
                   run_id=e['run_id'], baseline_run=e['baseline'], features=len(expected), pr_auc=m['pr_auc'],
                   roc_auc=m['roc_auc'], baseline_pr_auc=bm['pr_auc'], delta_pr_auc=m['pr_auc'] - bm['pr_auc'],
                   n_test=m['n_test'], n_test_pos=m['n_test_pos'], train_s=m['train_s'],
                   train_n=m['audit']['train']['n'], train_pos=m['audit']['train']['n_pos'],
                   train_date_max=m['audit']['train']['date_max'])
        # Refit thresholds come from fitted rows; threshold metrics are not interpretable.
        if e['kind'] != 'refit':
            row.update(f1=m['f1'], baseline_f1=bm['f1'], delta_f1=m['f1'] - bm['f1'])
        if e['kind'] == 'tuned':
            row['best_params'] = str(read(out / 'best_params.json'))
        rows.append(row)
    return pd.DataFrame(rows)


def matched(e1, e3, n_boot, seed, meta):
    """S1 and S3 predictors on identical rows: S1 test rows inside the S3 test period."""
    p1, m1 = load(e1); p3, m3 = load(e3)
    common = np.intersect1d(p1.unit_id.values, p3.unit_id.values)
    a = p1.set_index('unit_id').loc[common].reset_index()
    b = p3.set_index('unit_id').loc[common].reset_index()
    assert pd.to_datetime(a.date).min() >= pd.to_datetime(p3.date).min()
    rows = paired(a, b, threshold(m1), threshold(m3), n_boot, seed, dict(meta, run_a=e1['run_id'], run_b=e3['run_id']))
    summary = dict(**meta, s1_full_ap=m1['pr_auc'], s1_on_matched_ap=average_precision_score(a.y_true, a.y_score),
                   s3_on_matched_ap=average_precision_score(b.y_true, b.y_score), s3_full_ap=m3['pr_auc'],
                   matched_rows=len(common), matched_positive_days=int(a.y_true.sum()),
                   matched_positive_users=int(a.loc[a.y_true == 1, 'user'].nunique()))
    summary['protocol_difference_matched'] = summary['s1_on_matched_ap'] - summary['s3_on_matched_ap']
    summary['raw_difference'] = summary['s1_full_ap'] - summary['s3_full_ap']
    return rows, summary


def run(records, n_boot=1000):
    old = earlier(); before = digest(old.values())
    tests = self_check()
    runs = verify(records, old)
    write_csv(runs, DEST / 'metrics_per_run.csv')
    done = {e['run_id']: e for e in records if (output(e['config']) / 'DONE').exists()}
    intervals, cohorts, i = [], [], 0

    def contrast(a, b, name):
        nonlocal i
        pa, ma = load(a); pb, mb = load(b); c = a['config']; i += 1
        return paired(pa, pb, threshold(ma), threshold(mb), n_boot, 20261024 + i,
                      dict(contrast=name, dataset=c['dataset'], model=c['model'], protocol=c['protocol'],
                           seed=c['seed'], run_a=a['run_id'], run_b=b['run_id']))

    for e in done.values():
        intervals += contrast(e, old[e['baseline']], f'{e["kind"]}_minus_baseline')
    for e in done.values():
        c = e['config']
        if e['kind'] == 'tuned':
            xgb = next(x for x in old.values() if x.get('kind') == 'baseline' and x['config']['model'] == 'xgb'
                       and all(x['config'][k] == c[k] for k in ['dataset', 'protocol', 'seed']))
            intervals += contrast(xgb, e, 'xgb_minus_tuned_lstm')
    # Matched-cohort random versus chronological fitting on identical test rows.
    pools = {'baseline': [x for x in old.values() if x.get('kind') == 'baseline'],
             'refit': [x for x in done.values() if x['kind'] == 'refit']}
    for variant, pool in pools.items():
        for dataset in ['r4.2', 'r5.2']:
            for model in FAMILIES:
                for seed in [11, 22]:
                    pick = lambda protocol: next((x for x in pool if x['config']['dataset'] == dataset and x['config']['model'] == model
                                                  and x['config']['protocol'] == protocol and x['config']['seed'] == seed), None)
                    e1, e3 = pick('S1'), pick('S3')
                    if e1 is None or e3 is None: continue
                    i += 1
                    rows, summary = matched(e1, e3, n_boot, 20261124 + i, dict(contrast=f'{variant}_s1_minus_s3_matched',
                        variant=variant, dataset=dataset, model=model, protocol='S1_vs_S3_matched', seed=seed))
                    intervals += rows; cohorts.append(summary)
    frame = pd.DataFrame(intervals); cohort = pd.DataFrame(cohorts)
    write_csv(frame, DEST / 'paired_intervals.csv'); write_csv(cohort, DEST / 'matched_s1_s3.csv')
    ranking = ranking_table(runs)
    write_csv(ranking, DEST / 'roc_versus_ap.csv')
    write_report(runs, frame, cohort, ranking, n_boot)
    assert digest(old.values()) == before, 'An earlier saved prediction changed during analysis'
    write_json(DEST / 'verification.json', dict(passed=True, verified_runs=len(runs), expected=len(records),
        earlier_runs_preserved=len(old), weighted_metric_self_checks=tests, paired_comparisons=int(len(frame) / 5),
        requested_bootstrap_resamples=n_boot, pair_alignment='unit_id, user, date and label equality asserted',
        refit_threshold_metrics='not interpreted; calibration rows are fitted'))


def ranking_table(runs):
    frame = pd.read_csv(ROOT / 'reports/research_paper/data/all_97_runs.csv')
    base = frame.loc[frame.phase.isin(['baseline', 'user_disjoint'])]
    out = base.groupby(['dataset', 'model', 'protocol']).agg(ap=('pr_auc', 'mean'), roc_auc=('roc_auc', 'mean'),
        runs=('pr_auc', 'size'), prevalence=('n_test_pos', 'mean')).reset_index()
    out['prevalence'] = out.prevalence / base.groupby(['dataset', 'model', 'protocol']).n_test.mean().values
    return out


def write_report(runs, frame, cohort, ranking, n_boot):
    ap = frame.loc[frame.metric == 'pr_auc']
    text = '# Revision study: identity proxies, conventional refits, recurrent budgets and matched protocols\n\n'
    text += (f'{len(runs)} new runs verified from saved predictions; the 97 earlier runs are unchanged. '
             f'Paired intervals resample test users {n_boot} times with identical multiplicities for both predictors. '
             'They condition on fitted models and thresholds, are unadjusted for multiplicity and are exploratory.\n\n')
    text += '## New runs\n\n' + table(runs, [c for c in ['dataset', 'model', 'protocol', 'seed', 'kind', 'pr_auc',
        'baseline_pr_auc', 'delta_pr_auc', 'f1', 'delta_f1', 'roc_auc'] if c in runs]) + '\n\n'
    text += '## Variant minus baseline AP on identical test rows\n\n'
    text += table(ap.loc[ap.contrast.str.endswith('_minus_baseline')], ['contrast', 'dataset', 'model', 'protocol', 'seed',
        'difference', 'ci_lo', 'ci_hi', 'valid_resamples', 'positive_users']) + '\n\n'
    text += '## XGBoost minus tuned LSTM AP\n\n'
    text += table(ap.loc[ap.contrast == 'xgb_minus_tuned_lstm'], ['dataset', 'protocol', 'seed', 'value_a', 'value_b',
        'difference', 'ci_lo', 'ci_hi']) + '\n\n'
    text += ('## Matched random versus chronological fitting\n\n'
             'Rows are S1 test user-days inside the S3 test period, scored by an S1 model and an S3 model of the same family and seed. '
             'The raw difference compares different test cohorts; the matched difference uses identical rows. '
             'Baseline S1 fitting ends at the temporal-calibration boundary; refit S1 uses the full outer training partition.\n\n')
    if len(cohort):
        merged = cohort.merge(ap[['contrast', 'dataset', 'model', 'seed', 'ci_lo', 'ci_hi']],
                              on=['contrast', 'dataset', 'model', 'seed'])
        text += table(merged, ['variant', 'dataset', 'model', 'seed', 's1_full_ap', 's3_full_ap', 'raw_difference',
            's1_on_matched_ap', 's3_on_matched_ap', 'protocol_difference_matched', 'ci_lo', 'ci_hi',
            'matched_positive_days', 'matched_positive_users']) + '\n\n'
    text += '## ROC-AUC versus AP (baseline and user-disjoint means)\n\n' + table(ranking, list(ranking.columns)) + '\n\n'
    text += ('## Interpretation limits\n\n'
             'Refit thresholds are in-sample, so only AP and ROC-AUC are reported for refit runs. '
             'S3 refits close the validation/calibration gap but keep the seven-day embargo. '
             'Removing G3 tests psychometric and organizational proxies; G2 history can still identify users. '
             'Six tuning trials are a light search and do not establish an architecture optimum.\n\n'
             'Reproduce: `myenv/Scripts/python.exe -m src.bootstrap -m src.revision_study` (resumes completed runs).\n')
    (DEST / 'RESULTS.md').write_text(text, encoding='utf-8')
