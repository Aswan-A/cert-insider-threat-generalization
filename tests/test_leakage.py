import unittest
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from src.shared import Bundle, make_split, make_val, check_split_integrity, resample, load_table
from src.prepare import add_baselines
from src.make_splits import validation

def fixture():
    rows = [(f'u{u:02d}', d, int(u < 8 and d.day % 4 == 0), float(u + d.day))
        for u in range(20) for d in pd.date_range('2020-01-01', periods=100)]
    return pd.DataFrame(rows, columns=['user', 'date', 'label', 'count'])

class LeakageTests(unittest.TestCase):
    def test_protocols(self):
        df = fixture()
        for protocol in ['S1', 'S2', 'S3', 'S4', 'S5']:
            tr, te = make_split(df, protocol, 11, gap_days=7, roll_min_train_days=60)
            check_split_integrity(df, protocol, tr, te, 7)
            fit, val = validation(df, tr, protocol, 11, dict(val_frac=.3, gap_days=2))
            check_split_integrity(df, protocol, fit, val, 2)
            self.assertTrue(set(fit).isdisjoint(te)); self.assertTrue(set(val).isdisjoint(te))

    def test_causality(self):
        df = fixture().iloc[:100].copy(); groups = {'count': 'G1'}
        full = add_baselines(df.copy(), groups)
        truncated = add_baselines(df.iloc[:43].copy(), {'count': 'G1'})
        np.testing.assert_allclose(full.loc[42, list(groups)[1:]].astype(float), truncated.loc[42, list(groups)[1:]].astype(float))
        self.assertAlmostEqual(full.loc[42, 'count_past7_mean'], df.loc[35:41, 'count'].mean())

    def test_scaler_resampling(self):
        df = fixture(); tr, te = make_split(df, 'S1', 11); fit, val = make_val(df, tr, 'random', 11)
        bundle = Bundle(df, ['count'], fit, val, te)
        np.testing.assert_allclose(bundle.scaler.mean_, df['count'].iloc[fit].mean())
        before = bundle.tab(te).copy(); count = len(val)
        bundle.train_tab('smote', 11, smote_ratio=.5)
        np.testing.assert_array_equal(bundle.tab(te), before); self.assertEqual(count, len(bundle.val_idx))

    def test_sequence_calendar_and_future(self):
        df = fixture().iloc[:5].drop(index=2).reset_index(drop=True)
        bundle = Bundle(df, ['count'], [0, 1], [2], [3])
        window = bundle.windows([2], 3)[0]
        np.testing.assert_array_equal(window[:, -1], [1, 0, 1])
        altered = df.copy(); altered.loc[3, 'count'] = 100000
        b2 = Bundle(altered, ['count'], [0, 1], [2], [3])
        np.testing.assert_array_equal(window, b2.windows([2], 3)[0])

    def test_label_metadata_excluded(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as tmp:
            df = fixture(); df['scenario_id'] = df.label; df['insider_flag'] = df.label
            path = Path(tmp) / 'features.csv'; df.to_csv(path, index=False)
            _, features = load_table(path)
            self.assertEqual(features, ['count'])

    def test_lazy_smote_and_hybrid_freeze(self):
        import torch
        from src.models.recurrent import LazySMOTE
        from src.models.lstm_rf import fit
        df = fixture().iloc[:200].copy(); tr, te = make_split(df, 'S1', 11); fit_idx, val = make_val(df, tr, 'random', 11)
        bundle = Bundle(df, ['count'], fit_idx, val, te)
        cfg = dict(seed=11, imbalance='smote', smote_ratio=.5, window_days=3, batch_size=32,
            device='cuda:0' if torch.cuda.is_available() else 'cpu', amp=False, epochs=1, patience=2,
            sequence_ram_limit_gb=1, model_params={'hidden_size': 8}, hybrid_rf={'n_estimators': 5, 'n_jobs': 1})
        dataset = LazySMOTE(bundle, cfg)
        self.assertEqual(len(dataset.real), len(fit_idx))
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as tmp:
            model, predict = fit(bundle, cfg, Path(tmp))
            before = {k: v.clone() for k, v in model['encoder'].state_dict().items()}
            predict(te)
            self.assertTrue(all(not p.requires_grad for p in model['encoder'].parameters()))
            self.assertTrue(all(torch.equal(v, before[k]) for k, v in model['encoder'].state_dict().items()))

if __name__ == '__main__': unittest.main()
