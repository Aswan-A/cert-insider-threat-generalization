"""Joint user-cluster uncertainty for all test metrics at fixed validation thresholds."""
import numpy as np
import pandas as pd
from src.shared import ranking_metrics, metrics_at

def cluster_intervals(y, scores, users, dates, threshold, n_boot, seed, insider_flags=None):
    y, scores, users, dates = map(np.asarray, [y, scores, users, dates])
    codes, unique = pd.factorize(users)
    order = np.argsort(-scores, kind='stable')
    ends = np.r_[np.flatnonzero(np.diff(scores[order])), len(scores) - 1]
    predicted = scores >= threshold
    insider_target = y if insider_flags is None else y * np.asarray(insider_flags)
    positive_users = np.bincount(codes, weights=insider_target, minlength=len(unique)) > 0
    detected_users = np.bincount(codes, weights=insider_target * predicted, minlength=len(unique)) > 0
    day_codes = pd.factorize(pd.to_datetime(dates).normalize())[0]
    rng = np.random.RandomState(seed); values = {}
    for _ in range(n_boot):
        pick = rng.randint(0, len(unique), len(unique))
        cluster_counts = np.bincount(pick, minlength=len(unique))
        weights = cluster_counts[codes]
        pos = float(np.dot(weights, y)); neg = float(weights.sum() - pos)
        # Frequency weights are exactly equivalent to repeating each sampled
        # user's rows. Sorting the score order once avoids 1000 repeated sorts.
        tp_curve = np.cumsum((weights * y)[order])[ends]
        fp_curve = np.cumsum((weights * (1 - y))[order])[ends]
        recall = np.r_[0., tp_curve / pos] if pos else np.full(len(ends)+1, np.nan)
        fpr = np.r_[0., fp_curve / neg] if neg else np.full(len(ends)+1, np.nan)
        precision = np.divide(tp_curve, tp_curve + fp_curve, out=np.zeros_like(tp_curve, dtype=float), where=(tp_curve + fp_curve) > 0)
        ap = float(np.dot(np.diff(recall), precision)) if pos and neg else np.nan
        tp = float(np.dot(weights, y * predicted)); fp = float(np.dot(weights, (1-y) * predicted))
        fn, tn = pos - tp, neg - fp
        prec = tp / (tp + fp) if tp + fp else 0.; rec = tp / pos if pos else np.nan
        denominator = (tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)
        n_days = int((np.bincount(day_codes, weights=weights) > 0).sum())
        result = dict(pr_auc=ap, pr_auc_lift=ap / (pos / (pos+neg)) if pos else np.nan, roc_auc=float(np.trapezoid(recall, fpr)),
            prevalence=pos/(pos+neg), recall_at_fpr1=float(recall[fpr <= .01][-1]) if pos and neg else np.nan,
            recall_at_fpr0_1=float(recall[fpr <= .001][-1]) if pos and neg else np.nan,
            precision=prec, recall=rec, f1=2*prec*rec/(prec+rec) if np.isfinite(rec) and prec+rec else 0.,
            accuracy=(tp+tn)/(pos+neg), fpr=fp/neg if neg else np.nan, balanced_acc=(rec+tn/neg)/2 if pos and neg else np.nan,
            mcc=(tp*tn-fp*fn)/np.sqrt(denominator) if denominator else 0., alerts_per_day=(tp+fp)/max(1,n_days),
            user_recall=float(cluster_counts[detected_users].sum()/cluster_counts[positive_users].sum()) if cluster_counts[positive_users].sum() else np.nan)
        result['recall_at_fpr0.1'] = result.pop('recall_at_fpr0_1')
        for key, value in result.items():
            if key not in ['threshold', 'tp', 'fp', 'fn', 'tn', 'n_test', 'n_test_pos', 'insiders_in_test']:
                if isinstance(value, (float, int)) and np.isfinite(value): values.setdefault(key, []).append(value)
    return {key: {'lo': float(np.quantile(v, .025)), 'hi': float(np.quantile(v, .975)),
                  'valid_resamples': len(v)} for key, v in values.items()}
