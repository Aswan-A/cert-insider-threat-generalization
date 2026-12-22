"""Lazy calendar windows, small GPU batches, mixed precision and epoch resume."""
import copy
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, TensorDataset
from sklearn.metrics import average_precision_score

class LazySMOTE(Dataset):
    """Exact SMOTE neighbour interpolation on flattened minority windows.

    Keep original windows lazy. Generate synthetic windows on demand from fixed
    random neighbour choices, avoiding materialising the majority W*F matrix.
    """
    def __init__(self, bundle, cfg):
        from sklearn.neighbors import NearestNeighbors
        self.real = Windows(bundle, bundle.fit_idx, cfg['window_days'])
        y = bundle.y[bundle.fit_idx]
        pos = bundle.fit_idx[y == 1]
        self.minority = bundle.windows(pos, cfg['window_days'])
        needed = max(0, int((y == 0).sum() * cfg['smote_ratio']) - len(pos))
        if len(pos) < 2: needed = 0
        self.a = self.b = np.empty(0, dtype=int); self.steps = np.empty(0)
        if needed:
            flat = self.minority.reshape(len(pos), -1)
            k = min(5, len(pos) - 1)
            neighbours = NearestNeighbors(n_neighbors=k + 1).fit(flat).kneighbors(flat, return_distance=False)[:, 1:]
            rng = np.random.RandomState(cfg['seed'])
            picks = rng.randint(0, len(pos) * k, needed)
            self.a = picks // k; self.b = neighbours[self.a, picks % k]
            self.steps = rng.uniform(size=needed)
    def __len__(self):
        return len(self.real) + len(self.a)
    def __getitem__(self, i):
        if i < len(self.real): return self.real[i]
        j = i - len(self.real)
        x = self.minority[self.a[j]] + self.steps[j] * (self.minority[self.b[j]] - self.minority[self.a[j]])
        return torch.from_numpy(x.astype('float32')), torch.tensor(1.0)
    def __getitems__(self, indices):
        indices = np.asarray(indices)
        real = indices < len(self.real)
        values = np.empty((len(indices), self.real.window, self.real.bundle.X.shape[1] + 1), dtype='float32')
        labels = np.ones(len(indices), dtype='float32')
        if real.any():
            rows = self.real.idx[indices[real]]
            values[real] = self.real.bundle.windows(rows, self.real.window)
            labels[real] = self.real.bundle.y[rows]
        if (~real).any():
            j = indices[~real] - len(self.real)
            values[~real] = self.minority[self.a[j]] + self.steps[j, None, None] * (self.minority[self.b[j]] - self.minority[self.a[j]])
        return [(torch.from_numpy(x), torch.tensor(y)) for x, y in zip(values, labels)]

class Windows(Dataset):
    def __init__(self, bundle, idx, window):
        self.bundle, self.idx, self.window = bundle, np.asarray(idx), window
    def __len__(self):
        return len(self.idx)
    def __getitem__(self, i):
        r = self.idx[i]
        return torch.from_numpy(self.bundle.windows([r], self.window)[0]), torch.tensor(float(self.bundle.y[r]))
    def __getitems__(self, indices):
        rows = self.idx[np.asarray(indices)]
        values = self.bundle.windows(rows, self.window)
        labels = self.bundle.y[rows].astype('float32')
        return [(torch.from_numpy(x), torch.tensor(y)) for x, y in zip(values, labels)]

class Recurrent(nn.Module):
    def __init__(self, features, kind, hidden_size=64, num_layers=1, dropout=0.1, **unused):
        super().__init__()
        self.rnn = (nn.LSTM if kind == 'lstm' else nn.GRU)(features, hidden_size, num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.dropout, self.head = nn.Dropout(dropout), nn.Linear(hidden_size, 1)
    def forward(self, x, embedding=False):
        h, _ = self.rnn(x)
        z = h[:, -1]
        return z if embedding else self.head(self.dropout(z)).squeeze(-1)

def loader(bundle, idx, cfg, shuffle=False):
    return DataLoader(Windows(bundle, idx, cfg['window_days']), batch_size=cfg['batch_size'],
        shuffle=shuffle, num_workers=0, pin_memory=cfg['device'].startswith('cuda'))

def infer(model, bundle, idx, cfg, embedding=False):
    model.eval()
    parts = []
    with torch.inference_mode():
        for X, _ in loader(bundle, idx, cfg):
            v = model(X.to(cfg['device'], non_blocking=True), embedding)
            parts.append((v if embedding else v.sigmoid()).float().cpu().numpy())
    return np.concatenate(parts) if parts else np.empty(0)

def fit_recurrent(bundle, cfg, out, kind):
    if cfg['device'].startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable in myenv; no silent CPU fallback')
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    model = Recurrent(bundle.X.shape[1] + 1, kind, **cfg['model_params']).to(cfg['device'])
    optim = torch.optim.AdamW(model.parameters(), lr=cfg['model_params'].get('learning_rate', 0.001))
    amp = cfg['amp'] and cfg['device'].startswith('cuda')
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    w = bundle.pos_weight(bundle.fit_idx) if cfg['imbalance'] == 'class_weight' else 1
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(w, device=cfg['device']))
    if cfg['imbalance'] == 'smote':
        train = DataLoader(LazySMOTE(bundle, cfg), batch_size=cfg['batch_size'], shuffle=True,
                           num_workers=0, pin_memory=amp)
    elif cfg['imbalance'] == 'smoteenn':
        from src.sequence_enn import edited_windows
        data = edited_windows(LazySMOTE(bundle, cfg), bundle, cfg)
        train = DataLoader(data, batch_size=cfg['batch_size'], shuffle=True, num_workers=0, pin_memory=amp)
    else:
        train = loader(bundle, bundle.fit_idx, cfg, True)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / 'latest.pt'
    start, best, stale, weights = 0, -np.inf, 0, copy.deepcopy(model.state_dict())
    if ckpt.exists():
        s = torch.load(ckpt, map_location=cfg['device'], weights_only=False)
        model.load_state_dict(s['model']); optim.load_state_dict(s['optim']); scaler.load_state_dict(s['scaler'])
        start, best, stale, weights = s['epoch'] + 1, s['best'], s['stale'], s['weights']
        torch.set_rng_state(s['rng'].cpu()); np.random.set_state(s['np_rng']); random.setstate(s['py_rng'])
        if amp:
            torch.cuda.set_rng_state_all([v.cpu() for v in s['cuda_rng']])
    for epoch in range(start, cfg['epochs']):
        if stale >= cfg['patience']:
            break
        model.train()
        for X, y in train:
            X, y = X.to(cfg['device'], non_blocking=True), y.to(cfg['device'], non_blocking=True)
            optim.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda' if amp else 'cpu', enabled=amp):
                loss = criterion(model(X), y)
            scaler.scale(loss).backward(); scaler.unscale_(optim)
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            scaler.step(optim); scaler.update()
        vy = bundle.y[bundle.val_idx]
        score = average_precision_score(vy, infer(model, bundle, bundle.val_idx, cfg)) if len(np.unique(vy)) == 2 else -float(loss.detach())
        if score > best:
            best, stale, weights = score, 0, copy.deepcopy(model.state_dict())
        else:
            stale += 1
        torch.save(dict(epoch=epoch, model=model.state_dict(), optim=optim.state_dict(), scaler=scaler.state_dict(),
            best=best, stale=stale, weights=weights, rng=torch.get_rng_state(), np_rng=np.random.get_state(),
            py_rng=random.getstate(), cuda_rng=torch.cuda.get_rng_state_all() if amp else []), out / 'latest.tmp')
        (out / 'latest.tmp').replace(ckpt)
        print(f'{kind} epoch {epoch + 1}: validation AP={score:.5f}', flush=True)
    model.load_state_dict(weights); model.eval()
    return model, lambda idx: infer(model, bundle, idx, cfg)
