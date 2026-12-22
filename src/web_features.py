"""Add fixed, label-independent HTTP category counts and shifted baselines."""
import argparse
import json
import pandas as pd
from src.config import ROOT, load, completed, marker, write_json, state
from src.prepare import add_baselines

def augment(version, cfg):
    patterns = load('configs/http_categories.yaml'); effective_cfg = dict(cfg, http_categories=patterns)
    if completed('S04_HTTP', version, effective_cfg): return
    info = json.loads((ROOT / 'data/interim' / version / 'http.json').read_text())
    if info['audit']['duplicates']:
        raise ValueError('HTTP category pass requires deduplicated URLs; raw duplicate IDs found. Retain URLs in ingest before running category pass.')
    pieces = []
    for chunk in pd.read_csv(ROOT / cfg['raw'] / version / 'http.csv',
            usecols=['id', 'date', 'user', 'url'], dtype=str, chunksize=cfg['chunk_rows']):
        ts = pd.to_datetime(chunk.date, format='%m/%d/%Y %H:%M:%S', errors='coerce')
        good = ts.notna() & chunk.user.notna() & chunk.id.notna()
        chunk = chunk.loc[good]; ts = ts.loc[good]
        counts = pd.DataFrame({'user': chunk.user, 'date': ts.dt.normalize()})
        for name, pattern in patterns.items(): counts['http_' + name] = chunk.url.fillna('').str.contains(pattern, case=False, regex=True).astype('int32')
        pieces.append(counts.groupby(['user', 'date']).sum())
        if len(pieces) >= 10: pieces = [pd.concat(pieces).groupby(level=[0, 1]).sum()]
    categories = pd.concat(pieces).groupby(level=[0, 1]).sum().reset_index()
    out = ROOT / cfg['processed'] / version
    df = pd.read_parquet(out / 'user_day_features.parquet')
    groups = json.loads((out / 'feature_groups.json').read_text())
    added = {c: 'G1' for c in categories if c not in ['user', 'date']}
    df = df.merge(categories, on=['user', 'date'], how='left').sort_values(['user', 'date']).reset_index(drop=True)
    df[list(added)] = df[list(added)].fillna(0).astype('float32')
    df = add_baselines(df, added); groups.update(added)
    tmp = out / 'http_features.tmp.parquet'; df.to_parquet(tmp, index=False); tmp.replace(out / 'user_day_features.parquet')
    write_json(out / 'feature_groups.json', groups)
    from src.config import data_manifest
    data_manifest(out)
    marker('S04_HTTP', version, effective_cfg, [out / 'user_day_features.parquet', out / 'feature_groups.json'])
    state('S04', f'{version}: HTTP categories and causal histories added', 'peer features and validation')

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--dataset', default='r4.2'); a = ap.parse_args(); augment(a.dataset, load())
