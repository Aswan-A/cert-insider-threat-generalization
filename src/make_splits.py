"""S06-S07: persist split IDs, validation partitions and power audits."""
import argparse
import numpy as np
from src.config import ROOT, load, completed, marker, state, write_json
from src.shared import load_table, make_split, make_val, auto_val_mode, check_split_integrity, split_audit, n_rolling_folds

def validation(df, train, protocol, seed, cfg):
    mode = auto_val_mode(protocol)
    if protocol == 'S4':
        fit, val = make_val(df, train, 'temporal', seed, cfg['val_frac'], cfg['gap_days'])
        from Code.Common.common import _split_users
        fit_u, val_u = _split_users(df.iloc[train], seed, cfg['val_frac'])
        return fit[df.iloc[fit].user.isin(fit_u)], val[df.iloc[val].user.isin(val_u)]
    return make_val(df, train, mode, seed, cfg['val_frac'], cfg['gap_days'])

def generate(version, cfg, protocols=None, repair=False):
    import hashlib, shutil, inspect
    from datetime import datetime
    from Code.Common.common import _cutoff, _split_users
    split_functions = [make_split, make_val, auto_val_mode, check_split_integrity, split_audit, n_rolling_folds, _cutoff, _split_users]
    signature = hashlib.sha256((ROOT / 'src/make_splits.py').read_bytes() + ''.join(inspect.getsource(f) for f in split_functions).encode()).hexdigest()
    checkpoint_cfg = dict(cfg, split_implementation=signature)
    if repair:
        if not version.startswith('__') and any((ROOT / cfg['results'] / version / 'runs').glob('*/DONE')):
            raise RuntimeError('Cannot repair split memberships after study runs have completed')
        archive = ROOT / 'logs/repairs' / f'{version}_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
        archive.mkdir(parents=True, exist_ok=True)
        for code in ['S06', 'S07']:
            old = ROOT / 'checkpoints' / f'{code}_{version}.done'
            if old.exists(): old.replace(archive / old.name)
        for old in (ROOT / 'splits' / version).glob('*.json'): shutil.copy2(old, archive / old.name)
        state('S06', f'{version}: earlier split markers archived for implementation correction; no study runs existed', 'regenerate and audit splits')
    if completed('S07', version, checkpoint_cfg): return
    df, _ = load_table(ROOT / cfg['processed'] / version / 'user_day_features.parquet')
    directory = ROOT / 'splits' / version; directory.mkdir(parents=True, exist_ok=True)
    audits, outputs = [], []
    folds = n_rolling_folds(df, cfg['roll_min_train_days'], cfg['roll_test_days'])
    df[['unit_id']].to_parquet(directory / 'unit_ids.parquet', index=False)
    for protocol in protocols or ['S1', 'S2', 'S3', 'S4', 'S5']:
        rows = []
        for seed in cfg['seeds']:
            # Five partitions repeated across ten model seeds (explicitly recorded).
            partition_seed = cfg['seeds'][cfg['seeds'].index(seed) % 5]
            for fold in (range(folds) if protocol == 'S5' else [0]):
                tr, te = make_split(df, protocol, partition_seed if protocol in ['S2', 'S4'] else seed,
                    cfg['train_frac'], cfg['gap_days'], fold, cfg['roll_min_train_days'], cfg['roll_test_days'])
                check_split_integrity(df, protocol, tr, te, cfg['gap_days'])
                validation_seed = partition_seed if protocol in ['S2', 'S4'] else seed
                fit, val = validation(df, tr, protocol, validation_seed, cfg)
                # Reserve both calibration schemes before training, to compare
                # threshold transfer without scoring rows used to fit the model.
                _, vr = make_val(df, tr, 'random', seed, cfg['val_frac'], cfg['gap_days'])
                _, vt = make_val(df, tr, 'temporal', seed, cfg['val_frac'], cfg['gap_days'])
                if protocol in ['S2', 'S4']:
                    held_users = set(df.user.iloc[val])
                    vr = vr[df.user.iloc[vr].isin(held_users)]
                    vt = vt[df.user.iloc[vt].isin(held_users)]
                fit = np.setdiff1d(fit, np.union1d(vr, vt))
                if not len(fit) or not len(val): raise ValueError(f'Empty validation/fit: {version}/{protocol}/{seed}')
                check_split_integrity(df, protocol, fit, val, cfg['gap_days'])
                indices_file = f'{protocol}_{seed}_{fold}.npz'
                np.savez_compressed(directory / indices_file, fit=fit.astype('int32'), val=val.astype('int32'),
                    test=te.astype('int32'), val_random=vr.astype('int32'), val_temporal=vt.astype('int32'))
                entry = dict(seed=seed, partition_seed=partition_seed, fold=fold, indices_file=indices_file,
                    unit_ids_file='unit_ids.parquet', encoding='positions into saved ordered unit_ids')
                outputs.append(directory / indices_file)
                rows.append(entry)
                audit = dict(dataset=version, protocol=protocol, seed=seed, partition_seed=partition_seed, fold=fold,
                    train=split_audit(df, fit), val=split_audit(df, val), test=split_audit(df, te))
                audit['underpowered'] = audit['test']['n_pos'] < 10 or audit['test']['n_insiders'] < 3
                audit['zero_positive_test'] = audit['test']['n_pos'] == 0
                audit['zero_positive_fit'] = audit['train']['n_pos'] == 0
                audit['scenario_counts'] = {side: df.iloc[ix].loc[lambda x: x.label == 1].scenario_id.value_counts().to_dict()
                    for side, ix in [('train', fit), ('val', val), ('test', te)]}
                audits.append(audit)
        path = directory / f'{protocol}.json'; write_json(path, rows); outputs.append(path)
    write_json(directory / 'audit.json', audits)
    import pandas as pd
    flat = []
    for a in audits:
        row = {k: v for k, v in a.items() if k not in ['train', 'val', 'test', 'scenario_counts']}
        for side in ['train', 'val', 'test']: row.update({f'{side}_{k}': v for k, v in a[side].items()})
        flat.append(row)
    table = ROOT / f'reports/tables/split_audit_{version}.csv'; table.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(flat).to_csv(table, index=False)
    marker('S06', version, checkpoint_cfg, outputs); marker('S07', version, checkpoint_cfg, [directory / 'audit.json', table])
    state('S07', f'{version}: {len(audits)} splits audited; {sum(a["underpowered"] for a in audits)} underpowered', 'python -m src.run_grid --tier P0 --resume')

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--dataset', default='r4.2'); ap.add_argument('--repair', action='store_true'); args = ap.parse_args()
    generate(args.dataset, load(), repair=args.repair)
