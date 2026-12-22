"""Hybrid: supervised LSTM frozen before RF fits on train embeddings."""
from sklearn.ensemble import RandomForestClassifier
from src.shared import resample
from .recurrent import fit_recurrent, infer

def fit(bundle, cfg, out):
    encoder, _ = fit_recurrent(bundle, cfg, out, 'lstm')
    for p in encoder.parameters():
        p.requires_grad_(False)
    X = infer(encoder, bundle, bundle.fit_idx, cfg, True)
    X, y = resample(X, bundle.y[bundle.fit_idx], cfg['imbalance'], cfg['seed'], cfg['smote_ratio'])
    forest = RandomForestClassifier(**cfg['hybrid_rf'], random_state=cfg['seed'],
        class_weight='balanced' if cfg['imbalance'] == 'class_weight' else None)
    forest.fit(X, y)
    return {'encoder': encoder, 'forest': forest}, lambda idx: forest.predict_proba(infer(encoder, bundle, idx, cfg, True))[:, 1]
