"""Exact, disk-backed ENN filtering of flattened training windows."""
import hashlib
import json
import shutil
import inspect
from pathlib import Path
import numpy as np
from sklearn.neighbors import NearestNeighbors
from torch.utils.data import Dataset
from src.config import ROOT

class SelectedWindows(Dataset):
    def __init__(self, base, selected): self.base, self.selected = base, selected
    def __len__(self): return len(self.selected)
    def __getitem__(self, i): return self.base[int(self.selected[i])]
    def __getitems__(self, indices): return self.base.__getitems__(self.selected[np.asarray(indices)])

def edited_windows(base, bundle, cfg):
    identity = dict(dataset=cfg.get('dataset'), data=cfg.get('dataset_fingerprint'), seed=cfg['seed'],
                    window=cfg['window_days'], features=bundle.feat_cols, ratio=cfg['smote_ratio'])
    sha = hashlib.sha256(json.dumps(identity, sort_keys=True).encode())
    sha.update(bundle.fit_idx.tobytes()); sha.update(bundle.scaler.mean_.tobytes()); sha.update(bundle.scaler.scale_.tobytes())
    sha.update(Path(__file__).read_bytes()); sha.update(inspect.getsource(type(base)).encode()); sha.update(inspect.getsource(type(bundle)).encode())
    folder = ROOT / 'data/interim/sequence_enn'; folder.mkdir(parents=True, exist_ok=True)
    key = sha.hexdigest()[:20]; result = folder / f'{key}_selected.npz'
    if result.exists():
        with np.load(result) as saved: return SelectedWindows(base, saved['indices'])
    n, w, f = len(base), cfg['window_days'], bundle.X.shape[1] + 1
    required = n*w*f*4
    if shutil.disk_usage(ROOT).free < required + 2*1024**3: raise OSError('Insufficient scratch disk for exact sequence SMOTEENN')
    path = (folder / f'{key}_windows.mmap').resolve()
    if path.parent != folder.resolve(): raise ValueError('Unsafe ENN scratch path')
    matrix = np.memmap(path, dtype='float32', mode='w+', shape=(n, w*f))
    labels = np.r_[bundle.y[bundle.fit_idx], np.ones(n-len(bundle.fit_idx), dtype='int64')]
    try:
        for start in range(0, n, 512):
            batch = base.__getitems__(np.arange(start, min(n, start+512)))
            matrix[start:start+len(batch)] = np.stack([x.numpy().reshape(-1) for x, _ in batch])
        matrix.flush()
        neighbours = NearestNeighbors(n_neighbors=4, metric='euclidean').fit(matrix)
        keep = np.empty(n, dtype=bool)
        for start in range(0, n, 256):
            stop = min(n, start+256)
            nearest = neighbours.kneighbors(matrix[start:stop], return_distance=False)[:, 1:]
            keep[start:stop] = np.all(labels[nearest] == labels[start:stop, None], axis=1)
            if start % 25600 == 0: print(f'Exact sequence ENN: {stop:,}/{n:,} windows', flush=True)
        selected = np.r_[np.flatnonzero(keep & (labels == 0)), np.flatnonzero(keep & (labels == 1))]
        np.savez_compressed(result, indices=selected)
        del neighbours
    finally:
        matrix._mmap.close()
        if path.exists() and path.parent == folder.resolve(): path.unlink()
    return SelectedWindows(base, selected)
