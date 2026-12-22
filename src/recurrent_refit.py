"""Full-window refits of the recurrent baselines (fixed epochs, no model selection); never edits earlier artefacts.

The baseline recurrent runs are fitted on rows that exclude the validation and both calibration
sets, so S1 fitting stops where the temporal calibration begins and S3 fitting ends on
24 November 2010 although its test starts on 6 February 2011. Here LSTM and GRU are refitted
on the complete outer training partition (splits/revision_refit, as for the XGBoost/RF refits)
with the baseline settings. Validation rows are then inside the fitting data, so early stopping
is replaced by a preselected epoch count: the epoch at which the corresponding baseline run
reached its best validation AP. The final weights are used; no refit-time selection.

Contrasts (paired user-cluster intervals, 1,000 resamples): refit minus baseline on the
baseline test rows, and the refitted S1 minus S3 models on the matched rows (S1 test rows
inside the S3 test period). Only threshold-free ranking metrics are interpreted.
"""
import argparse
import json
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import ROOT
from src.oneday_robustness import read, output
from src.paper_analysis import paired
from src.scenario_generalization import entry
from src.sequential_r42_report import write_csv
from src.shared import Bundle, load_table, set_seed
from src.models.recurrent import Recurrent, loader, infer
from src.xgb_r42_report import table

DEST = ROOT / 'reports/revision_study/recurrent_refit'
REFIT = ROOT / 'splits/revision_refit'
SEEDS = {'S1': [11, 22, 33], 'S3': [11, 22]}


def best_epochs(e):
    s = torch.load(output(e['config']) / 'ckpt/final/latest.pt', map_location='cpu', weights_only=False)
    return int(s['epoch'] - s['stale'] + 1)


def train(bundle, cfg, kind, epochs):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    set_seed(cfg['seed'])
    model = Recurrent(bundle.X.shape[1] + 1, kind, **cfg['model_params']).to(cfg['device'])
    optim = torch.optim.AdamW(model.parameters(), lr=cfg['model_params'].get('learning_rate', 0.001))
    amp = cfg['amp'] and cfg['device'].startswith('cuda')
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(1, device=cfg['device']))
    batches = loader(bundle, bundle.fit_idx, cfg, True)
    for epoch in range(epochs):
        model.train()
        for X, y in batches:
            X, y = X.to(cfg['device'], non_blocking=True), y.to(cfg['device'], non_blocking=True)
            optim.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda' if amp else 'cpu', enabled=amp):
                loss = criterion(model(X), y)
            scaler.scale(loss).backward(); scaler.unscale_(optim)
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            scaler.step(optim); scaler.update()
        print(f'{kind} epoch {epoch + 1}/{epochs}: last batch loss {float(loss):.5f}', flush=True)
    model.eval()
    return lambda idx: infer(model, bundle, idx, cfg)


def fit_all(models):
    DEST.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset in ['r4.2', 'r5.2']:
        base = entry(dataset, 'lstm', 'S1', 11)['config']
        df, feats = load_table(ROOT / base['processed'] / dataset / 'user_day_features.parquet')
        groups = json.loads((ROOT / base['processed'] / dataset / 'feature_groups.json').read_text())
        feats = [f for f in feats if groups[f] in base['feature_groups']]
        assert np.array_equal(pd.read_parquet(REFIT / dataset / 'unit_ids.parquet').unit_id.values, df.unit_id.values)
        for model in models:
            for protocol, seeds in SEEDS.items():
                for seed in seeds:
                    path = DEST / f'{dataset}_{model}_{protocol}_{seed}.parquet'
                    e = entry(dataset, model, protocol, seed); cfg = e['config']
                    epochs = best_epochs(e)
                    if not path.exists():
                        split = next(x for x in read(REFIT / dataset / f'{protocol}.json') if x['seed'] == seed)
                        with np.load(REFIT / dataset / split['indices_file']) as z: fit, test = z['fit'].astype(int), z['test'].astype(int)
                        bundle = Bundle(df, feats, fit, fit[:0], test); bundle.sequence_unit = cfg.get('sequence_unit', 'day')
                        print('START', dataset, model, protocol, seed, 'epochs', epochs, 'fit rows', len(fit), flush=True)
                        score = np.asarray(train(bundle, cfg, model, epochs)(test), dtype='float32')
                        pred = df.iloc[test][['unit_id', 'user', 'date', 'scenario_id']].copy()
                        pred['y_true'], pred['y_score'] = df.label.iloc[test].to_numpy().astype('int8'), score
                        pred.to_parquet(path, index=False)
                        del bundle; torch.cuda.empty_cache()
                    pred = pd.read_parquet(path)
                    rows.append(dict(dataset=dataset, model=model, protocol=protocol, seed=seed, epochs=epochs,
                                     refit_ap=average_precision_score(pred.y_true, pred.y_score),
                                     refit_roc_auc=roc_auc_score(pred.y_true, pred.y_score),
                                     baseline_ap=read(output(cfg) / 'metrics.json')['pr_auc']))
                    print(rows[-1], flush=True)
        del df
    return pd.DataFrame(rows)


def contrasts(models, n_boot):
    out, cohorts, i = [], [], 0
    ap = lambda f: average_precision_score(f.y_true, f.y_score)
    for dataset in ['r4.2', 'r5.2']:
        for model in models:
            refit = {}
            for protocol, seeds in SEEDS.items():
                for seed in seeds:
                    e = entry(dataset, model, protocol, seed)
                    b = pd.read_parquet(output(e['config']) / 'predictions.parquet')
                    r = pd.read_parquet(DEST / f'{dataset}_{model}_{protocol}_{seed}.parquet').set_index('unit_id').loc[b.unit_id].reset_index()
                    refit[protocol, seed] = r; i += 1
                    out += paired(r, b, .5, .5, n_boot, 20261026 + i, dict(contrast='refit_minus_baseline', dataset=dataset,
                                                                         model=model, protocol=protocol, seed=seed))
            for seed in [11, 22]:
                p1, p3 = refit['S1', seed], refit['S3', seed]
                common = np.intersect1d(p1.unit_id.values, p3.unit_id.values)
                a = p1.set_index('unit_id').loc[common].reset_index(); c = p3.set_index('unit_id').loc[common].reset_index()
                assert pd.to_datetime(a.date).min() >= pd.to_datetime(p3.date).min()
                i += 1
                out += paired(a, c, .5, .5, n_boot, 20261126 + i, dict(contrast='refit_s1_minus_s3_matched', dataset=dataset,
                                                                       model=model, protocol='S1_vs_S3_matched', seed=seed))
                cohorts.append(dict(dataset=dataset, model=model, seed=seed, s1_on_matched_ap=ap(a), s3_on_matched_ap=ap(c),
                                    matched_difference=ap(a) - ap(c), matched_rows=len(common), matched_positive_days=int(a.y_true.sum()),
                                    matched_positive_users=int(a.loc[a.y_true == 1, 'user'].nunique())))
    frame = pd.DataFrame(out)
    return frame.loc[frame.metric == 'pr_auc'].reset_index(drop=True), pd.DataFrame(cohorts)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--models', nargs='+', default=['lstm', 'gru']); p.add_argument('--bootstrap', type=int, default=1000)
    a = p.parse_args()
    assert torch.cuda.is_available(), 'CUDA unavailable; no silent CPU substitution'
    runs = fit_all(a.models)
    write_csv(runs, DEST / 'runs.csv')
    pairs, cohort = contrasts(a.models, a.bootstrap)
    write_csv(pairs, DEST / 'paired_intervals.csv'); write_csv(cohort, DEST / 'matched_s1_s3.csv')
    keep = ['contrast', 'dataset', 'model', 'protocol', 'seed', 'value_a', 'value_b', 'difference', 'ci_lo', 'ci_hi',
            'valid_resamples', 'positive_users', 'positive_days']
    (DEST / 'RESULTS.md').write_text('# Full-window recurrent refits (fixed preselected epochs)\n\n' + __doc__.split('\n\n', 1)[1] + '\n\n'
        '## Runs\n\n' + table(runs, list(runs.columns)) + '\n\n## Matched S1 vs S3 (refits)\n\n' + table(cohort, list(cohort.columns)) +
        '\n\n## Paired AP intervals\n\n' + table(pairs, keep) + '\n', encoding='utf-8')
    print(cohort.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
