"""A11: benign-only LSTM reconstruction; anomaly scores, not probabilities."""
import copy
import numpy as np
import torch
from torch import nn
from .recurrent import loader

class Autoencoder(nn.Module):
    def __init__(self, features, hidden_size=64, num_layers=1, dropout=.1, **unused):
        super().__init__()
        self.encoder = nn.LSTM(features, hidden_size, num_layers, batch_first=True,
                               dropout=dropout if num_layers > 1 else 0)
        self.decoder = nn.LSTM(hidden_size, hidden_size, num_layers, batch_first=True)
        self.output = nn.Linear(hidden_size, features - 1)
    def forward(self, x):
        _, (h, _) = self.encoder(x)
        repeated = h[-1].unsqueeze(1).expand(-1, x.shape[1], -1)
        decoded, _ = self.decoder(repeated)
        return self.output(decoded)

def reconstruction(model, X):
    mask = X[:, :, -1:]
    square = (model(X) - X[:, :, :-1]).square() * mask
    return square.sum(dim=(1, 2)) / (mask.sum(dim=(1, 2)) * (X.shape[2] - 1)).clamp_min(1)

def fit(bundle, cfg, out):
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    torch.use_deterministic_algorithms(True)
    model = Autoencoder(bundle.X.shape[1] + 1, **cfg['model_params']).to(cfg['device'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['model_params'].get('learning_rate', .001))
    normal = bundle.fit_idx[bundle.y[bundle.fit_idx] == 0]
    normal_val = bundle.val_idx[bundle.y[bundle.val_idx] == 0]
    if not len(normal_val): raise ValueError('Autoencoder needs benign validation rows')
    out.mkdir(parents=True, exist_ok=True); checkpoint = out / 'latest.pt'
    start, best, stale, weights = 0, np.inf, 0, copy.deepcopy(model.state_dict())
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location=cfg['device'], weights_only=False)
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        start, best, stale, weights = saved['epoch'] + 1, saved['best'], saved['stale'], saved['weights']
        torch.set_rng_state(saved['rng'].cpu()); torch.cuda.set_rng_state_all([x.cpu() for x in saved['cuda_rng']])
    for epoch in range(start, cfg['epochs']):
        if stale >= cfg['patience']: break
        model.train()
        for X, _ in loader(bundle, normal, cfg, True):
            X = X.to(cfg['device']); optimizer.zero_grad(set_to_none=True)
            loss = reconstruction(model, X).mean(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1); optimizer.step()
        model.eval(); total = count = 0
        with torch.inference_mode():
            for X, _ in loader(bundle, normal_val, cfg):
                errors = reconstruction(model, X.to(cfg['device']))
                total += errors.sum().item(); count += len(errors)
        score = total / count
        if score < best: best, stale, weights = score, 0, copy.deepcopy(model.state_dict())
        else: stale += 1
        torch.save(dict(epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(), best=best,
                        stale=stale, weights=weights, rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all()), out / 'latest.tmp')
        (out / 'latest.tmp').replace(checkpoint)
        print(f'lstm_ae epoch {epoch + 1}: benign validation MSE={score:.6f}', flush=True)
    model.load_state_dict(weights); model.eval()
    def predict(indices):
        parts = []
        with torch.inference_mode():
            for X, _ in loader(bundle, indices, cfg): parts.append(reconstruction(model, X.to(cfg['device'])).cpu().numpy())
        return np.concatenate(parts) if parts else np.empty(0)
    return model, predict
