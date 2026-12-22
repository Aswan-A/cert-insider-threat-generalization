"""Exposure-aware daily alerts with exact user-cluster frequency bootstrap."""
import numpy as np
import pandas as pd

def update(pred, metrics, n_boot, seed):
    users, roster = pd.factorize(pred.user)
    dates, days = pd.factorize(pd.DatetimeIndex(pd.to_datetime(pred.date)).normalize())
    if not len(roster) or not len(days): return
    exposure = np.zeros((len(roster), len(days)), dtype='float32')
    exposure[users, dates] = 1
    point_denominator = exposure.sum(axis=0)
    rng = np.random.RandomState(seed)
    draws = rng.randint(0, len(roster), size=(n_boot, len(roster)))
    counts = np.asarray([np.bincount(draw, minlength=len(roster)) for draw in draws], dtype='float32')
    denominators = counts @ exposure
    codes = users * len(days) + dates; scores = pred.y_score.to_numpy()
    cache = {}
    for name, policy in metrics['policies'].items():
        threshold = policy.get('threshold'); threshold = np.inf if threshold is None else threshold
        if threshold not in cache:
            alerts = np.bincount(codes, weights=scores >= threshold, minlength=len(roster) * len(days)).reshape(exposure.shape).astype('float32')
            point = float(np.mean(alerts.sum(axis=0) / point_denominator) * 1000)
            numerators = counts @ alerts
            ratios = np.divide(numerators, denominators, out=np.full_like(numerators, np.nan), where=denominators > 0)
            values = np.nanmean(ratios, axis=1) * 1000
            lo, hi = np.quantile(values[np.isfinite(values)], [.025, .975])
            cache[threshold] = point, dict(lo=float(lo), hi=float(hi), valid_resamples=int(np.isfinite(values).sum()))
        point, interval = cache[threshold]
        policy['alerts_per_1000_users_per_day'] = point
        if name == metrics['headline_policy']:
            metrics['alerts_per_1000_users_per_day'] = point
            metrics['cluster_bootstrap_intervals']['alerts_per_1000_users_per_day'] = interval
    metrics['mean_tested_users_per_day'] = float(point_denominator.mean())
    metrics['n_observed_test_days'] = len(days)
    metrics['alert_exposure_normalisation'] = 'mean daily alerts / distinct users with tested units on that day × 1000; replicated bootstrap users count as separate employee copies'

