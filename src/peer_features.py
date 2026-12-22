"""Optional G4: deviation from role peers' strictly past daily activity."""
import argparse
import json
import pandas as pd
from src.config import ROOT, load, write_json, marker, state

def augment(version, cfg):
    out = ROOT / cfg['processed'] / version
    groups = json.loads((out / 'feature_groups.json').read_text())
    if any(g == 'G4' for g in groups.values()): return
    df = pd.read_parquet(out / 'user_day_features.parquet')
    if 'role_hash' not in df: raise ValueError('G4 requires causal HR role snapshots')
    raw = [c for c, group in groups.items() if group == 'G1']
    peers = df.groupby(['role_hash', 'date'], sort=True)[raw].mean().reset_index()
    new = {}
    for c in raw:
        name = c + '_peer_past7_mean'
        peers[name] = peers.groupby('role_hash')[c].transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean()).fillna(0)
        groups[name] = 'G4'; new[name] = 'G4'
    df = df.merge(peers[['role_hash', 'date'] + list(new)], on=['role_hash', 'date'], how='left')
    for c in raw:
        name = c + '_peer_deviation'; df[name] = df[c] - df[c + '_peer_past7_mean']; groups[name] = 'G4'
    df = df.sort_values(['user', 'date']).reset_index(drop=True)
    df[[c for c, g in groups.items() if g == 'G4']] = df[[c for c, g in groups.items() if g == 'G4']].astype('float32')
    temp = out / 'peer_features.tmp.parquet'; df.to_parquet(temp, index=False); temp.replace(out / 'user_day_features.parquet')
    write_json(out / 'feature_groups.json', groups)
    from src.config import data_manifest
    data_manifest(out)
    marker('S04_G4', version, cfg, [out / 'user_day_features.parquet', out / 'feature_groups.json'])
    state('S04', f'{version}: causal role-peer features available for A1', 'validate')

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--dataset', default='r4.2'); a = ap.parse_args(); augment(a.dataset, load())
