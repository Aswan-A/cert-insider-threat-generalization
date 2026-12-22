"""Boosted family: CUDA histogram XGBoost."""
from xgboost import XGBClassifier

def fit(bundle, cfg, out):
    X, y, idx = bundle.train_tab(cfg['imbalance'], cfg['seed'], smote_ratio=cfg['smote_ratio'])
    model = XGBClassifier(**cfg['model_params'], device=cfg['device'], tree_method='hist',
        eval_metric='aucpr', random_state=cfg['seed'],
        scale_pos_weight=bundle.pos_weight(idx) if cfg['imbalance'] == 'class_weight' else 1)
    model.fit(X, y, eval_set=[(bundle.tab(bundle.val_idx), bundle.y[bundle.val_idx])], verbose=False)
    import json
    actual = json.loads(model.get_booster().save_config())['learner']['generic_param']['device']
    if cfg['device'].startswith('cuda') and not actual.startswith('cuda'):
        raise RuntimeError(f'XGBoost requested CUDA but selected {actual}')
    return model, lambda idx: model.predict_proba(bundle.tab(idx))[:, 1]
