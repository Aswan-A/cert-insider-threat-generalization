"""S01-S05: chunked CERT ingestion, exact observable labels and causal daily features."""
import argparse
import csv
import json
import sqlite3
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from src.config import ROOT, load, completed, marker, state, write_json

SOURCES = ['logon', 'device', 'file', 'email', 'http']

def attachment_stats(values):
    """r4 counts versus r5/r6 semicolon-separated filename(byte-size) lists."""
    raw = values.fillna('').astype(str).str.strip()
    numeric = pd.to_numeric(raw, errors='coerce')
    counts = numeric.fillna(0).astype('float64')
    listed = numeric.isna() & raw.ne('')
    if listed.any(): counts.loc[listed] = raw[listed].str.split(';').map(lambda tokens: sum(bool(t.strip()) for t in tokens))
    size_known = raw.str.contains(r'\(\d+\)(?:;|$)', regex=True)
    sizes = pd.Series(0., index=values.index)
    if size_known.any(): sizes.loc[size_known] = raw[size_known].str.findall(r'\((\d+)\)(?=;|$)').map(lambda sizes: sum(map(int, sizes)))
    return counts, sizes, bool(size_known.any())

def answers(raw, version):
    master = pd.read_csv(raw / 'answers/insiders.csv', dtype=str)
    incidents = master[master.dataset == version.removeprefix('r')]
    mapping = {}
    for row in incidents.itertuples():
        matches = list((raw / 'answers').rglob(row.details))
        if len(matches) != 1: raise ValueError(f'Expected one observable file for {row.details}')
        with matches[0].open(encoding='utf-8-sig', newline='') as f:
            for fields in csv.reader(f):
                if len(fields) < 5: continue
                source, event, date, user = fields[:4]
                if source not in SOURCES: raise ValueError(f'Unknown answer source {source}')
                key = (source, event)
                val = (user, pd.to_datetime(date, format='%m/%d/%Y %H:%M:%S').normalize(), row.scenario)
                if key in mapping and mapping[key] != val: raise ValueError(f'Conflicting answer {key}')
                mapping[key] = val
    return incidents, mapping

def add_baselines(daily, groups):
    extra = {}
    for col in list(groups):
        if groups[col] != 'G1': continue
        g = daily.groupby('user', sort=False)[col]
        for w in (7, 14, 30):
            mean = g.transform(lambda s: s.shift(1).rolling(w, min_periods=1).mean()).fillna(0)
            std = g.transform(lambda s: s.shift(1).rolling(w, min_periods=2).std()).fillna(0)
            for name, value in [('mean', mean), ('std', std), ('z', ((daily[col] - mean) / std.clip(lower=1)).clip(-20, 20))]:
                key = f'{col}_past{w}_{name}'
                extra[key] = value.astype('float32'); groups[key] = 'G2'
    return pd.concat([daily, pd.DataFrame(extra, index=daily.index)], axis=1)

def prepare(version, cfg):
    raw = ROOT / cfg['raw']; folder = raw / version
    output = ROOT / cfg['processed'] / version
    interim = ROOT / 'data/interim' / version
    output.mkdir(parents=True, exist_ok=True); interim.mkdir(parents=True, exist_ok=True)
    if completed('S05', version, cfg):
        finalize_metadata(version, cfg, output, interim)
        for source in SOURCES:
            scratch = (interim / f'{source}_dedup.sqlite').resolve()
            if scratch.parent == interim.resolve() and scratch.is_file(): scratch.unlink()
        return
    incidents, malicious = answers(raw, version)
    inventory = dict(version=version, files={p.name: p.stat().st_size for p in folder.glob('*.csv')},
        insiders=int(incidents.user.nunique()), incidents=len(incidents), answer_events=len(malicious))
    write_json(interim / 'inventory.json', inventory)
    marker('S01', version, cfg, [interim / 'inventory.json'])
    state('S01', f'{version}: {inventory["insiders"]} insiders, {len(malicious)} answer events', 'ingest')
    aggregates, label_rows, audit, matched = [], [], {}, set()
    for source in SOURCES:
        done = interim / f'{source}.json'
        if done.exists():
            info = json.loads(done.read_text())
            if info['config_hash'] != __import__('src.config', fromlist=['digest']).digest(cfg): raise RuntimeError('Ingest config changed')
            aggregates.append(pd.read_parquet(interim / f'{source}_daily.parquet'))
            label_rows.extend(info['labels']); matched.update(tuple(x) for x in info['matched'])
            audit[source] = info['audit']; continue
        header = pd.read_csv(folder / f'{source}.csv', nrows=0).columns
        wanted = [x for x in ['id', 'date', 'user', 'pc', 'activity', 'size', 'attachments', 'attachment_count', 'to', 'cc', 'bcc', 'to_removable_media', 'from_removable_media'] if x in header]
        writer, pieces, labels, seen_answer = None, [], [], []
        # Disk-backed unique IDs avoid a many-million-entry Python set.
        scratch = (interim / f'{source}_dedup.sqlite').resolve()
        if scratch.parent != interim.resolve(): raise ValueError('Unsafe scratch database path')
        # This source is not checkpointed; its scratch database can be rebuilt.
        if scratch.is_file(): scratch.unlink()
        db = sqlite3.connect(scratch)
        db.execute('PRAGMA journal_mode=OFF')
        db.execute('PRAGMA synchronous=OFF')
        db.execute('PRAGMA cache_size=-65536')
        db.execute('DROP TABLE IF EXISTS seen'); db.execute('CREATE TABLE seen (id TEXT PRIMARY KEY)')
        before = after = duplicate = invalid = 0
        try:
            for n, chunk in enumerate(pd.read_csv(folder / f'{source}.csv', usecols=wanted, dtype=str, chunksize=cfg['chunk_rows'])):
                if shutil.disk_usage(ROOT).free < 2 * 1024**3:
                    raise OSError('Less than 2 GB free during ingestion; source scratch retained for inspection')
                before += len(chunk)
                ts = pd.to_datetime(chunk.date, format='%m/%d/%Y %H:%M:%S', errors='coerce')
                valid = ts.notna() & chunk.user.notna() & chunk.id.notna()
                invalid += int((~valid).sum()); chunk = chunk.loc[valid].copy(); chunk['ts'] = ts.loc[valid]
                keep = []
                for event in chunk.id:
                    keep.append(db.execute('INSERT OR IGNORE INTO seen VALUES (?)', (event,)).rowcount == 1)
                db.commit(); duplicate += int((~np.asarray(keep)).sum())
                chunk = chunk.loc[keep]; after += len(chunk)
                chunk['date'] = chunk.ts.dt.normalize()
                for event, user, date in zip(chunk.id, chunk.user, chunk.date):
                    key = (source, event)
                    if key in malicious:
                        au, ad, scenario = malicious[key]
                        if user != au or date != ad: raise ValueError(f'Answer mismatch {key}')
                        labels.append(dict(user=user, date=str(date.date()), scenario_id=scenario)); seen_answer.append(key)
                events = pd.DataFrame(dict(id=chunk.id, user=chunk.user, ts=chunk.ts, date=chunk.date,
                    source=source, activity=chunk.get('activity', pd.Series('', index=chunk.index)).fillna(''), pc=chunk.pc.fillna('')))
                table = pa.Table.from_pandas(events, preserve_index=False)
                if writer is None: writer = pq.ParquetWriter(interim / f'{source}_events.parquet', table.schema, compression='zstd')
                writer.write_table(table)
                counts = pd.DataFrame({'user': chunk.user, 'date': chunk.date, f'{source}_count': 1,
                    f'{source}_afterhours': ((chunk.ts.dt.hour < 8) | (chunk.ts.dt.hour >= 18)).astype(int)})
                if 'activity' in chunk:
                    for activity in sorted(chunk.activity.dropna().unique()):
                        counts[f'{source}_{str(activity).lower().replace(" ", "_")}'] = (chunk.activity == activity).astype(int)
                for col in ('size',):
                    if col in chunk: counts[f'{source}_{col}'] = pd.to_numeric(chunk[col], errors='coerce').fillna(0)
                if 'attachments' in chunk or 'attachment_count' in chunk:
                    count, sizes, size_available = attachment_stats(chunk['attachments'] if 'attachments' in chunk else chunk['attachment_count'])
                    counts[f'{source}_attachments'] = count
                    if size_available: counts[f'{source}_attachment_bytes'] = sizes
                if source == 'email':
                    recipients = chunk[[x for x in ('to', 'cc', 'bcc') if x in chunk]].fillna('').agg(';'.join, axis=1)
                    counts['email_external'] = recipients.map(lambda s: sum('@' in a and not a.lower().endswith('@dtaa.com') for a in s.split(';')))
                for col in ('to_removable_media', 'from_removable_media'):
                    if col in chunk: counts[f'file_{col}'] = chunk[col].str.lower().isin(['true', '1']).astype(int)
                pieces.append(counts.groupby(['user', 'date']).sum())
                if len(pieces) >= 10: pieces = [pd.concat(pieces).groupby(level=[0, 1]).sum()]
                print(f'{version} {source}: {after:,} events', flush=True)
        finally:
            if writer: writer.close()
            db.close()
        daily = pd.concat(pieces).fillna(0).groupby(level=[0, 1]).sum().reset_index()
        daily.to_parquet(interim / f'{source}_daily.parquet', index=False)
        audit[source] = dict(before=before, after=after, duplicates=duplicate, invalid=invalid)
        from src.config import digest
        write_json(done, dict(config_hash=digest(cfg), audit=audit[source], labels=labels, matched=seen_answer))
        # Remove this step's scratch database once its persisted aggregate is safe.
        scratch = (interim / f'{source}_dedup.sqlite').resolve()
        if scratch.parent == interim.resolve(): scratch.unlink()
        aggregates.append(daily); label_rows.extend(labels); matched.update(seen_answer)
        state('S02', f'{version}/{source}: {after:,} cleaned events', 'continue ingestion')
    missing = set(malicious) - matched
    if missing: raise ValueError(f'{len(missing)} ground truth events absent in raw data; first: {list(missing)[:5]}')
    write_json(interim / 'cleaning_audit.json', audit)
    marker('S02', version, cfg, [interim / f'{s}_events.parquet' for s in SOURCES], audit)
    labels = pd.DataFrame(label_rows).drop_duplicates()
    labels['date'] = pd.to_datetime(labels.date)
    labels = labels.groupby(['user', 'date']).scenario_id.agg(lambda x: ';'.join(sorted(set(x)))).reset_index()
    labels['label'] = 1; labels['insider_user_id'] = labels.user
    labels.to_parquet(output / 'labels.parquet', index=False)
    windows = labels.groupby('user').agg(first_malicious_day=('date', 'min'), last_malicious_day=('date', 'max'),
                                         malicious_days=('date', 'size')).reset_index()
    windows.to_parquet(output / 'insider_activity_windows.parquet', index=False)
    marker('S03', version, cfg, [output / 'labels.parquet'], {'positive_days': len(labels)})
    daily = aggregates[0].set_index(['user', 'date'])
    for a in aggregates[1:]: daily = daily.join(a.set_index(['user', 'date']), how='outer')
    users = sorted(daily.index.get_level_values('user').unique())
    dates = pd.date_range(daily.index.get_level_values('date').min(), daily.index.get_level_values('date').max())
    daily = daily.reindex(pd.MultiIndex.from_product([users, dates], names=['user', 'date'])).fillna(0).reset_index()
    groups = {c: 'G1' for c in daily if c not in ('user', 'date')}
    daily = add_baselines(daily, groups)
    psych = pd.read_csv(folder / 'psychometric.csv').rename(columns={'user_id': 'user'})
    psych = psych[['user', 'O', 'C', 'E', 'A', 'N']]
    daily = daily.merge(psych, on='user', how='left')
    for c in ['O', 'C', 'E', 'A', 'N']: groups[c] = 'G3'
    # Monthly HR snapshots: only the current/past month is available.
    hr = []
    for p in sorted((folder / 'LDAP').glob('*.csv')):
        frame = pd.read_csv(p, dtype=str).rename(columns={'user_id': 'user'})
        frame['snapshot'] = pd.Timestamp(p.stem + '-01'); hr.append(frame)
    if hr:
        hr = pd.concat(hr, ignore_index=True)
        for c in ['role', 'department', 'business_unit', 'functional_unit', 'team']:
            if c in hr:
                # Stable hash, no vocabulary learned from future/test rows.
                import hashlib
                hr[c + '_hash'] = hr[c].fillna('').map(lambda x: int(hashlib.sha1(x.encode()).hexdigest()[:6], 16) / 0xffffff)
                groups[c + '_hash'] = 'G3'
        columns = [c for c in groups if c.endswith('_hash')]
        daily = pd.merge_asof(daily.sort_values('date'), hr[['user', 'snapshot'] + columns].sort_values('snapshot'),
            by='user', left_on='date', right_on='snapshot', direction='backward').drop(columns='snapshot')
    daily = daily.merge(labels, on=['user', 'date'], how='left')
    daily['label'] = daily.label.fillna(0).astype('int8'); daily['scenario_id'] = daily.scenario_id.fillna('')
    daily['unit_id'] = daily.user + ':' + daily.date.dt.strftime('%Y-%m-%d')
    daily = daily.sort_values(['user', 'date']).reset_index(drop=True)
    daily[list(groups)] = daily[list(groups)].fillna(0).astype('float32')
    daily.to_parquet(output / 'user_day_features.parquet', index=False)
    write_json(output / 'feature_groups.json', groups)
    from src.config import data_manifest
    data_manifest(output)
    from src.validate import validate
    validate(version, cfg)
    inventory.update(users=len(users), positive_days=int(daily.label.sum()), date_min=str(dates.min()), date_max=str(dates.max()), user_days=len(daily))
    write_json(interim / 'inventory.json', inventory)
    marker('S04', version, cfg, [output / 'user_day_features.parquet', output / 'feature_groups.json'], inventory)
    seq = output / 'sequences'; seq.mkdir(exist_ok=True)
    daily[['unit_id', 'user', 'date', 'label']].to_parquet(seq / 'index.parquet', index=False)
    write_json(seq / 'manifest.json', dict(window_days=cfg['window_days'], storage='lazy calendar windows from daily table', mask='last channel', labels='target day only'))
    finalize_metadata(version, cfg, output, interim)
    marker('S05', version, cfg, [seq / 'index.parquet', seq / 'manifest.json'])
    state('S05', f'{version}: {len(daily):,} user-days prepared; exact labels matched', 'python -m src.make_splits')

def finalize_metadata(version, cfg, output, interim):
    import os
    labels = pd.read_parquet(output / 'labels.parquet')
    incidents, observable = answers(ROOT / cfg['raw'], version)
    known_insiders = set(incidents.user)
    owners = {}
    for incident in incidents.itertuples():
        source_path = next((ROOT / cfg['raw'] / 'answers').rglob(incident.details))
        with source_path.open(encoding='utf-8-sig', newline='') as f:
            for fields in csv.reader(f):
                if len(fields) < 4 or (fields[0], fields[1]) not in observable: continue
                actor, day, _ = observable[(fields[0], fields[1])]
                owners.setdefault((actor, day), set()).add(incident.user)
    labels['insider_user_id'] = [';'.join(sorted(owners[(r.user, r.date)])) for r in labels.itertuples()]
    labels.to_parquet(output / 'labels.parquet', index=False)
    if 'insider_user_id' not in labels:
        labels['insider_user_id'] = labels.user
        labels.to_parquet(output / 'labels.parquet', index=False)
        daily = pd.read_parquet(output / 'user_day_features.parquet')
        daily['insider_user_id'] = np.where(daily.label == 1, daily.user, '')
        daily.to_parquet(output / 'user_day_features.parquet', index=False)
        from src.config import data_manifest
        data_manifest(output)
    windows = labels.groupby('user').agg(first_malicious_day=('date', 'min'), last_malicious_day=('date', 'max'), malicious_days=('date', 'size')).reset_index()
    windows['insider_flag'] = windows.user.isin(known_insiders).astype('int8')
    windows.to_parquet(output / 'positive_user_activity_windows.parquet', index=False)
    windows[windows.insider_flag == 1].to_parquet(output / 'insider_activity_windows.parquet', index=False)
    daily = pd.read_parquet(output / 'user_day_features.parquet')
    daily['insider_flag'] = daily.user.isin(known_insiders).astype('int8')
    daily = daily.drop(columns='insider_user_id', errors='ignore').merge(labels[['user', 'date', 'insider_user_id']], on=['user', 'date'], how='left')
    daily['insider_user_id'] = daily.insider_user_id.fillna('')
    daily.to_parquet(output / 'user_day_features.parquet', index=False)
    from src.config import data_manifest
    data_manifest(output)
    inventory_path = interim / 'inventory.json'; inventory = json.loads(inventory_path.read_text())
    inventory.update(known_insiders=len(known_insiders), positive_observable_users=int(labels.user.nunique()))
    write_json(inventory_path, inventory)
    unified = interim / 'events.parquet'; unified.mkdir(exist_ok=True)
    for source in SOURCES:
        target = unified / f'{source}.parquet'
        if not target.exists(): os.link(interim / f'{source}_events.parquet', target)
    marker('S02', version, cfg, [unified, interim / 'cleaning_audit.json'])
    marker('S03', version, cfg, [output / 'labels.parquet', output / 'insider_activity_windows.parquet'])

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--dataset', default='r4.2'); args = ap.parse_args()
    prepare(args.dataset, load())
