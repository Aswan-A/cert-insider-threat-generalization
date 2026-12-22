"""A5 restricts outer training history before carving validation/calibration."""
import contextlib
import hashlib
import json
import os
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from src.config import ROOT, completed, marker, write_json
from src.shared import make_split, make_val, check_split_integrity, split_audit
from src.make_splits import validation

def signature():
    return hashlib.sha256((ROOT / 'src/ablation_windows.py').read_bytes()).hexdigest()

def prepare(c):
    months = c['train_months']; dataset = c['dataset']
    path = ROOT / c['processed'] / dataset / 'user_day_features.parquet'
    checkpoint = dict(dataset=dataset, months=months, seed=c['seed'], implementation=signature(),
        feature_fingerprint=c.get('dataset_fingerprint'), train_frac=c['train_frac'], gap_days=c['gap_days'], val_frac=c['val_frac'])
    tag = f'{dataset}_A5_months{months}_seed{c["seed"]}'
    directory = (ROOT / 'splits/ablation_windows' / f'A5_months{months}' / dataset).resolve()
    if not directory.is_relative_to(ROOT.resolve()): raise ValueError('A5 split directory outside workspace')
    directory.mkdir(parents=True, exist_ok=True)
    # All seeds must be present in the manifest read by run_one. Each seed has
    # its own marker; update the small manifest atomically after appending it.
    manifest = directory / 'S3.json'
    if completed('S06', tag, checkpoint): return directory.parent
    available = pq.ParquetFile(path).schema_arrow.names
    columns = [v for v in ['user', 'date', 'unit_id', 'label', 'scenario_id', 'insider_flag'] if v in available]
    df = pd.read_parquet(path, columns=columns).sort_values(['user', 'date']).reset_index(drop=True)
    train, test = make_split(df, 'S3', c['seed'], c['train_frac'], c['gap_days'])
    end = df.date.iloc[train].max(); beginning = end - pd.DateOffset(months=months)
    train = train[df.date.iloc[train].to_numpy() > beginning]
    fit, val = validation(df, train, 'S3', c['seed'], c)
    _, random = make_val(df, train, 'random', c['seed'], c['val_frac'], c['gap_days'])
    _, temporal = make_val(df, train, 'temporal', c['seed'], c['val_frac'], c['gap_days'])
    fit = np.setdiff1d(fit, np.union1d(random, temporal))
    check_split_integrity(df, 'S3', fit, val, c['gap_days'])
    check_split_integrity(df, 'S3', fit, test, c['gap_days'])
    if not len(fit) or not len(val): raise ValueError('A5 history too short for fit/validation and configured gap')
    ids = directory / 'unit_ids.parquet'
    if not ids.exists():
        original = ROOT / 'splits' / dataset / 'unit_ids.parquet'
        os.link(original, ids)
    filename = f'S3_{c["seed"]}_0.npz'
    np.savez_compressed(directory / filename, **{k: np.asarray(v, dtype='int32') for k, v in
        [('fit', fit), ('val', val), ('test', test), ('val_random', random), ('val_temporal', temporal)]})
    entry = dict(seed=c['seed'], fold=0, indices_file=filename, unit_ids_file='unit_ids.parquet',
        outer_training_start=str(beginning), outer_training_end=str(end), train_months=months)
    entries = json.loads(manifest.read_text()) if manifest.exists() else []
    entries = [v for v in entries if v['seed'] != c['seed']] + [entry]
    write_json(manifest, sorted(entries, key=lambda v: v['seed']))
    audit = dict(train=split_audit(df, fit), val=split_audit(df, val), test=split_audit(df, test),
        outer_training_start=str(beginning), outer_training_end=str(end), definition='restrict outer training then carve calibration; fixed original S3 test')
    audit_path = directory / f'audit_{c["seed"]}.json'; write_json(audit_path, audit)
    marker('S06', tag, checkpoint, [directory / filename, ids, manifest, audit_path])
    return directory.parent

class RoutedRoot:
    def __init__(self, split_root): self.split_root = split_root
    def __truediv__(self, name): return self.split_root if name == 'splits' else ROOT / name
    def __fspath__(self): return os.fspath(ROOT)

@contextlib.contextmanager
def runtime(c):
    import src.run_one as runner
    split_root = prepare(c); previous = runner.ROOT
    runner.ROOT = RoutedRoot(split_root)
    try: yield
    finally: runner.ROOT = previous
