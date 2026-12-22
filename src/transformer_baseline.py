"""Transformer check added after review: same features, 14-day windows and fit/validation/test
rows as the LSTM. Usage: python -m src.transformer_baseline [--datasets r4.2 r5.2]"""
import argparse
import copy
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn

from src.config import ROOT
from src.oneday_robustness import read
from src.scenario_generalization import FEATURES, entry, has
from src.sequential_r42_report import write_csv
from src.shared import Bundle

DEST = ROOT / 'reports/transformer'
WINDOW = 14
TAGS = ['S1s11', 'S2s11', 'S3s11', 'S3s22', 'S4s11']


def split(dataset, tag):
    protocol, seed = tag[:2], int(tag[3:])
    folder = ROOT / entry(dataset, 'xgb', 'S1', 11)['config']['split_root'] / dataset
    if protocol in ('S2', 'S4'): folder = ROOT / 'splits/user_disjoint' / dataset
    e = next(x for x in read(folder / f'{protocol}.json') if x['seed'] == seed)
    with np.load(folder / e['indices_file']) as z:
        return z['fit'].astype(int), z['val'].astype(int), z['test'].astype(int)


def recall_at_budget(y, s, day, k):
    """Share of positive user-days ranked within the top k users of their own day."""
    order = np.lexsort((-s, day))
    d = day[order]
    first = np.r_[0, np.flatnonzero(d[1:] != d[:-1]) + 1]
    rank = np.arange(len(d)) - np.repeat(first, np.diff(np.r_[first, len(d)]))
    hit = np.zeros(len(s), bool); hit[order] = rank < k
    return hit[y == 1].mean() if y.sum() else np.nan


class Encoder(nn.Module):
    def __init__(self, features, d=64, heads=4, layers=2, dropout=0.1):
        super().__init__()
        self.inp = nn.Linear(features, d)
        self.pos = nn.Parameter(torch.zeros(1, WINDOW, d))
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.head = nn.Linear(d, 1)

    def forward(self, x):
        pad = x[:, :, -1] == 0  # validity flag of the window position
        pad[:, -1] = False
        h = self.enc(self.inp(x) + self.pos, src_key_padding_mask=pad)
        return self.head(h[:, -1]).squeeze(-1)


def batches(bundle, idx, size, shuffle=False, rng=None):
    idx = rng.permutation(idx) if shuffle else idx
    for i in range(0, len(idx), size):
        rows = idx[i:i + size]
        yield torch.from_numpy(bundle.windows(rows, WINDOW)), torch.from_numpy(bundle.y[rows].astype(np.float32))


def predict(model, bundle, idx):
    model.eval(); out = []
    with torch.inference_mode(), torch.autocast('cuda'):
        for X, _ in batches(bundle, idx, 2048):
            out.append(model(X.cuda()).float().sigmoid().cpu().numpy())
    return np.concatenate(out)


def transformer(bundle, seed, epochs=8, patience=3):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = Encoder(bundle.X.shape[1] + 1).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler, loss_fn = torch.amp.GradScaler('cuda'), nn.BCEWithLogitsLoss()
    best, stale, weights = -1, 0, None
    for epoch in range(epochs):
        model.train()
        for X, y in batches(bundle, bundle.fit_idx, 512, True, rng):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda'):
                loss = loss_fn(model(X.cuda()), y.cuda())
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            scaler.step(opt); scaler.update()
        v = average_precision_score(bundle.y[bundle.val_idx], predict(model, bundle, bundle.val_idx))
        if v > best: best, stale, weights = v, 0, copy.deepcopy(model.state_dict())
        else: stale += 1
        print(f'  transformer epoch {epoch + 1}: validation AP {v:.4f}', flush=True)
        if stale >= patience: break
    model.load_state_dict(weights)
    return predict(model, bundle, bundle.test_idx)


def run(datasets, tags):
    DEST.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in datasets:
        df = pd.read_parquet(ROOT / f'data/processed/{d}/user_day_features.parquet',
                             columns=['user', 'date', 'label', 'scenario_id'] + FEATURES)
        y, scen, day = df.label.to_numpy(), df.scenario_id.astype(str).to_numpy(), df.date.to_numpy()
        scenarios = sorted({k for v in scen[y == 1] for k in v.split(';')})
        for tag in tags:
            fit, val, test = split(d, tag)
            bundle = Bundle(df[['user', 'date', 'label'] + FEATURES], FEATURES, fit, val, test)
            t = time.time()
            s = transformer(bundle, int(tag[3:]))
            yt, st = y[test], scen[test]
            row = dict(dataset=d, split=tag, model='transformer', seconds=round(time.time() - t, 1),
                       ap=average_precision_score(yt, s), auc=roc_auc_score(yt, s),
                       r10=recall_at_budget(yt, s, day[test], 10))
            for k in scenarios:
                m = (yt == 0) | has(st, k)
                row[f's{k}'] = average_precision_score(yt[m], s[m]) if yt[m].sum() else np.nan
            rows.append(row)
            print(row, flush=True)
            write_csv(pd.DataFrame(rows), DEST / 'transformer_runs.csv')
            del bundle


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--datasets', nargs='+', default=['r4.2', 'r5.2'])
    a = p.parse_args()
    run(a.datasets, TAGS)
