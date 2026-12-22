import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from src.config import ROOT, load
from src.evaluation import cluster_intervals
from src.shared import Bundle, set_seed, make_split, make_val
from src.models.lstm_ae import fit

class ExtendedTests(unittest.TestCase):
    def test_cluster_intervals(self):
        y = np.tile([0, 1, 0, 1], 4); scores = y * .7 + .1
        ci = cluster_intervals(y, scores, np.repeat(np.arange(4), 4), np.tile(np.arange(4), 4), .5, 20, 11)
        self.assertEqual(ci['pr_auc']['lo'], 1)
        self.assertEqual(ci['f1']['hi'], 1)
        self.assertEqual(ci['recall_at_fpr1']['valid_resamples'], 20)
    def test_autoencoder(self):
        df = pd.DataFrame([(f'u{u}', d, int(d.day % 7 == 0), float(d.day))
            for u in range(3) for d in pd.date_range('2020-01-01', periods=30)], columns=['user', 'date', 'label', 'x'])
        train, test = make_split(df, 'S1', 11); train, val = make_val(df, train, 'random', 11)
        bundle = Bundle(df, ['x'], train, val, test)
        cfg = dict(load(), model_params={'hidden_size': 8}, window_days=3, epochs=1, seed=11, batch_size=16)
        set_seed(11)
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            model, predict = fit(bundle, cfg, Path(temp))
            scores = predict(test)
            self.assertEqual(len(scores), len(test)); self.assertTrue(np.isfinite(scores).all())
            self.assertTrue((Path(temp) / 'latest.pt').exists())
    def test_negative_only_uncertainty_and_fpr_calibration(self):
        from src.shared import choose_thresholds
        y = np.zeros(2000, dtype=int); scores = np.zeros(2000, dtype='float32')
        thresholds = choose_thresholds(y, scores)
        self.assertTrue(thresholds['fallback'])
        self.assertEqual(int((scores >= thresholds['val_fpr0.1']).sum()), 0)
        ci = cluster_intervals(y, scores, np.repeat(np.arange(10), 200),
            pd.date_range('2020-01-01', periods=2000).to_numpy(), .5, 10, 11)
        self.assertEqual(ci['accuracy']['lo'], 1)
        self.assertNotIn('pr_auc', ci)
    def test_frequency_bootstrap_matches_expanded_clusters(self):
        from src.shared import ranking_metrics, metrics_at
        y = np.tile([0, 1, 0, 1], 4)
        scores = np.random.RandomState(7).uniform(size=16).round(1)
        users = np.repeat(np.arange(4), 4)
        dates = np.tile(pd.date_range('2020-01-01', periods=4).to_numpy(), 4)
        actual = cluster_intervals(y, scores, users, dates, .5, 30, 11)
        rng = np.random.RandomState(11); expected = {}
        for _ in range(30):
            chosen = rng.randint(0, 4, 4)
            indices = np.concatenate([np.flatnonzero(users == u) for u in chosen])
            values = ranking_metrics(y[indices], scores[indices])
            values.update(metrics_at(y[indices], scores[indices], .5, np.repeat(np.arange(4), 4), dates[indices]))
            for k in actual: expected.setdefault(k, []).append(values[k])
        for key in actual:
            np.testing.assert_allclose([actual[key]['lo'], actual[key]['hi']], np.quantile(expected[key], [.025, .975]), atol=1e-12)

if __name__ == '__main__': unittest.main()
