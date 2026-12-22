import unittest
import numpy as np
from imblearn.combine import SMOTEENN
from imblearn.over_sampling import SMOTE
from src.shared import Bundle
from src.models.recurrent import LazySMOTE
from src.sequence_enn import edited_windows
from test_leakage import fixture

class ENNTests(unittest.TestCase):
    def test_exact_filter_matches_imblearn(self):
        df = fixture().iloc[:150].copy()
        bundle = Bundle(df, ['count'], np.arange(120), np.arange(120,135), np.arange(135,150))
        cfg = dict(seed=11, window_days=3, smote_ratio=.7, dataset='__enn_fixture', dataset_fingerprint='fixture_v1')
        source = LazySMOTE(bundle, cfg)
        selected = edited_windows(source, bundle, cfg)
        X = bundle.windows(bundle.fit_idx, 3).reshape(len(bundle.fit_idx), -1)
        reference = SMOTEENN(smote=SMOTE(k_neighbors=5, sampling_strategy=.7, random_state=11), random_state=11)
        XX, yy = reference.fit_resample(X, bundle.y[bundle.fit_idx])
        actual = selected.__getitems__(np.arange(len(selected)))
        actual_x = np.stack([x.numpy().reshape(-1) for x, _ in actual])
        np.testing.assert_allclose(actual_x, XX, rtol=1e-5, atol=1e-6)
        np.testing.assert_array_equal(np.array([y.item() for _, y in actual]), yy)

if __name__ == '__main__': unittest.main()
