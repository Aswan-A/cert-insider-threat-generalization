import hashlib
import json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import yaml

ROOT = Path(__file__).resolve().parents[1]

def load(path='configs/base.yaml'):
    return yaml.safe_load((ROOT / path).read_text())

def digest(cfg):
    return hashlib.sha1(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()

def data_manifest(directory):
    directory = Path(directory); sha = hashlib.sha256()
    with (directory / 'user_day_features.parquet').open('rb') as f:
        while block := f.read(8 * 1024**2): sha.update(block)
    write_json(directory / 'data_manifest.json', dict(feature_table_sha256=sha.hexdigest()))

def write_json(path, value):
    import numpy as np
    def clean(v):
        if isinstance(v, dict): return {str(k): clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)): return [clean(x) for x in v]
        if isinstance(v, np.ndarray): return clean(v.tolist())
        if isinstance(v, np.generic): return clean(v.item())
        if isinstance(v, float) and not np.isfinite(v): return None
        if isinstance(v, Path): return str(v)
        return v
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(clean(value), indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)

def state(step, note, next_action):
    path = ROOT / 'STATE.md'
    now = datetime.now(ZoneInfo('Asia/Calcutta')).isoformat()
    from filelock import FileLock
    (ROOT / 'logs').mkdir(exist_ok=True)
    with FileLock(str(ROOT / 'logs/state.lock')):
        legacy = ROOT / 'logs/state_legacy.md'
        if path.exists() and not legacy.exists(): legacy.write_text(path.read_text(encoding='utf-8'), encoding='utf-8')
        with (ROOT / 'logs/state_events.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(dict(timestamp=now, step=step, note=note, next_action=next_action)) + '\n')
        versions = ['r4.2', 'r5.2', 'r6.2']; counts = {}; rows = []
        for version in versions:
            records = []
            for done in (ROOT / 'results' / version / 'runs').glob('*/DONE'):
                try: records.append(json.loads((done.parent / 'config.json').read_text()))
                except (OSError, ValueError): continue
            counts[version] = dict(completed_runs=len(records), core_runs=sum(c.get('ablation') == 'core' for c in records),
                                   ablation_runs=sum(c.get('ablation', 'core') != 'core' for c in records))
            for number in range(17):
                code = f'S{number:02}'
                complete = (ROOT / 'checkpoints' / f'{code}_{version}.done').exists()
                if number == 0: complete = (ROOT / 'checkpoints/S00_all.done').exists()
                rows.append(f'| {code} | {version} | {"done" if complete else "pending"} |')
        snapshot = dict(last_updated=now, current_step=step, current_note=note, experiment_runs=counts,
                        core_grid_planned=1800, next_action=next_action)
        write_json(ROOT / 'checkpoints/state.json', snapshot)
        text = '# STATE\n\nFull plan.md scope is active, including all datasets, grids, ablations and paper deliverables.\n\n'
        text += f'last_updated: {now}\ncurrent_step: {step}\ncurrent_note: {note}\nnext_action: {next_action}\n\n'
        text += 'Core grid planned: 1800 runs, plus rolling folds and ablations. Synthetic tests are excluded.\n\n'
        for version, count in counts.items(): text += f'{version}: {count["completed_runs"]} real-data runs complete ({count["core_runs"]} core; {count["ablation_runs"]} ablations).\n'
        text += '\n| Step | Dataset | Status |\n|---|---|---|\n' + '\n'.join(rows)
        text += '\n\nDetailed history: logs/state_events.jsonl. Earlier history: logs/state_legacy.md.\n'
        path.write_text(text, encoding='utf-8')

def marker(step, dataset, cfg, outputs, counts=None):
    write_json(ROOT / f'checkpoints/{step}_{dataset}.done', dict(config_hash=digest(cfg),
        timestamp=datetime.now(ZoneInfo('Asia/Calcutta')).isoformat(), git_commit=None,
        outputs=[str(p) for p in outputs], row_counts=counts or {}))

def completed(step, dataset, cfg):
    p = ROOT / f'checkpoints/{step}_{dataset}.done'
    if not p.exists(): return False
    v = json.loads(p.read_text())
    if v['config_hash'] != digest(cfg): raise RuntimeError(f'Config mismatch: {p}; existing outputs retained')
    if not all(Path(x).exists() for x in v['outputs']): raise RuntimeError(f'Missing checkpoint outputs: {p}')
    return True
