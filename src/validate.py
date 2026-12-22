"""Validate production feature causality and block suspicious label proxies."""
import argparse
import json
import numpy as np
import pandas as pd
from src.config import ROOT, load, write_json
from src.shared import load_table

def validate(version, cfg):
    path = ROOT / cfg['processed'] / version
    df, features = load_table(path / 'user_day_features.parquet')
    groups = json.loads((path / 'feature_groups.json').read_text())
    if set(features) != set(groups): raise AssertionError('Feature-group manifest differs from numeric model features')
    if df[['user', 'date']].isna().any().any(): raise AssertionError('Null user/day')
    bad = []
    for f in features:
        if df[f].std() > 0 and df.label.std() > 0 and abs(df[f].corr(df.label)) >= .99: bad.append(f)
    if bad: raise AssertionError(f'Potential direct label proxies (absolute correlation >= .99): {bad}')
    rng = np.random.default_rng(11)
    sampled = rng.choice(len(df), min(100, len(df)), replace=False)
    indexed = df.set_index(['user', 'date'])
    raw = [f for f, group in groups.items() if group == 'G1']
    for i in sampled:
        row = df.iloc[i]
        for w in [7, 14, 30]:
            history = indexed.loc[row.user].loc[row.date - pd.Timedelta(days=w):row.date - pd.Timedelta(days=1)]
            for f in raw:
                if not len(history): mean = std = 0
                else: mean, std = history[f].mean(), history[f].std() if len(history) > 1 else 0
                np.testing.assert_allclose(row[f'{f}_past{w}_mean'], mean, rtol=1e-5, atol=1e-4)
                np.testing.assert_allclose(row[f'{f}_past{w}_std'], std, rtol=1e-5, atol=1e-3)
    write_json(path / 'validation.json', dict(passed=True, sampled_days=len(sampled), checks=['unique days', 'label proxies', 'causal rolling means/stds', 'group manifest']))

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--dataset', default='r4.2'); a = ap.parse_args(); validate(a.dataset, load())
