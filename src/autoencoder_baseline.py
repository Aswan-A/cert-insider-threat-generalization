"""Autoencoder label-free baseline on the 220 features (GPU; never edits earlier artefacts).

A dense autoencoder (220-128-32-128-220, ReLU) is trained with mean squared error on the
standardized, clipped features of the unlabelled fit rows of each frozen partition (S1 seeds
11, 22, 33; S3 seeds 11, 22) and scores each test day by its reconstruction error. It sees no
labels, so every scenario is unseen. Same partitions and scaling as
scenario_holdout_extensions (Isolation Forest, max user z).
"""
import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.config import ROOT, write_json
from src.oneday_robustness import read
from src.scenario_generalization import FEATURES, SEEDS, entry, has
from src.sequential_r42_report import write_csv
from src.xgb_r42_report import table

DEST = ROOT / 'reports/scenario_holdout_extensions'


def autoencoder(zf, zt, seed, epochs, device):
    torch.manual_seed(seed)
    d = zf.shape[1]
    net = torch.nn.Sequential(torch.nn.Linear(d, 128), torch.nn.ReLU(), torch.nn.Linear(128, 32), torch.nn.ReLU(),
                              torch.nn.Linear(32, 128), torch.nn.ReLU(), torch.nn.Linear(128, d)).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    x = torch.from_numpy(zf).to(device)
    g = torch.Generator(device='cpu').manual_seed(seed)
    for epoch in range(epochs):
        order = torch.randperm(len(x), generator=g)
        total = 0.0
        for i in range(0, len(x), 2048):
            b = x[order[i:i + 2048].to(device)]
            loss = ((net(b) - b) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); total += loss.item() * len(b)
        print(f'  epoch {epoch + 1} loss {total / len(x):.4f}', flush=True)
    net.eval(); out = []
    with torch.no_grad():
        t = torch.from_numpy(zt)
        for i in range(0, len(t), 65536):
            b = t[i:i + 65536].to(device)
            out.append(((net(b) - b) ** 2).mean(1).cpu().numpy())
    return np.concatenate(out)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--epochs', type=int, default=10)
    a = p.parse_args()
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    rows = []
    for dataset in ['r4.2', 'r5.2']:
        folder = ROOT / entry(dataset, 'rf', 'S1', 11)['config']['split_root'] / dataset
        df = pd.read_parquet(ROOT / f'data/processed/{dataset}/user_day_features.parquet', columns=['label', 'scenario_id'] + FEATURES)
        y, scen = df.label.to_numpy(), df.scenario_id.astype(str).to_numpy()
        X = np.nan_to_num(df[FEATURES].to_numpy(np.float32)); del df
        scenarios = sorted({k for v in scen[y == 1] for k in v.split(';')})
        for protocol, seeds in SEEDS.items():
            entries = read(folder / f'{protocol}.json')
            for seed in seeds:
                e = next(x for x in entries if x['seed'] == seed)
                with np.load(folder / e['indices_file']) as z: fit, test = z['fit'].astype(int), z['test'].astype(int)
                scaler = StandardScaler().fit(X[fit])
                zf = np.clip(scaler.transform(X[fit]), -10, 10).astype(np.float32)
                zt = np.clip(scaler.transform(X[test]), -10, 10).astype(np.float32)
                print(dataset, protocol, seed, flush=True)
                s = autoencoder(zf, zt, seed, a.epochs, device)
                yt, st = y[test], scen[test]
                meta = dict(dataset=dataset, protocol=protocol, seed=seed, score='autoencoder')
                rows.append(dict(**meta, scope='all', positives=int(yt.sum()), chance=yt.mean(),
                                 ap=average_precision_score(yt, s), roc_auc=roc_auc_score(yt, s)))
                for k in scenarios:
                    m = (yt == 0) | has(st, k)
                    rows.append(dict(**meta, scope=f'scenario {k}', positives=int(yt[m].sum()), chance=yt[m].mean(),
                                     ap=average_precision_score(yt[m], s[m]), roc_auc=roc_auc_score(yt[m], s[m])))
                print(rows[-len(scenarios) - 1], flush=True)
                write_csv(pd.DataFrame(rows), DEST / 'autoencoder_baseline.csv')
    frame = pd.DataFrame(rows)
    mean = frame.groupby(['dataset', 'protocol', 'scope']).agg(positives=('positives', 'mean'), chance=('chance', 'mean'),
                                                              ap=('ap', 'mean'), roc_auc=('roc_auc', 'mean')).reset_index()
    (DEST / 'AUTOENCODER.md').write_text(f'# Autoencoder label-free baseline ({a.epochs} epochs, mean over seeds)\n\n' +
                                         table(mean, list(mean.columns)) + '\n', encoding='utf-8')
    write_json(DEST / 'autoencoder_status.json', dict(stage='complete', rows=len(rows)))


if __name__ == '__main__':
    main()
