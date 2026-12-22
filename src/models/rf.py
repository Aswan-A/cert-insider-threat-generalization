"""Tree family: CPU Random Forest."""
from sklearn.ensemble import RandomForestClassifier

def fit(bundle, cfg, out):
    X, y, _ = bundle.train_tab(cfg['imbalance'], cfg['seed'], smote_ratio=cfg['smote_ratio'])
    model = RandomForestClassifier(**cfg['model_params'], random_state=cfg['seed'],
        class_weight='balanced' if cfg['imbalance'] == 'class_weight' else None)
    model.fit(X, y)
    return model, lambda idx: model.predict_proba(bundle.tab(idx))[:, 1]
