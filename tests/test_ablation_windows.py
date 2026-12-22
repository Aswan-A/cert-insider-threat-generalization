import unittest
import numpy as np
import pandas as pd
from src.config import ROOT, load, write_json, data_manifest
from src.make_splits import generate
from src.run_one import resolved, execute
from src.ablation_windows import prepare, runtime, signature
from test_leakage import fixture

class TrainingWindowTests(unittest.TestCase):
    def test_window_precedes_validation_and_test_is_fixed(self):
        name = '__integration_training_window_' + signature()[:8]; directory = ROOT / 'data/processed' / name
        directory.mkdir(parents=True, exist_ok=True)
        df = fixture(); df['unit_id'] = df.user + ':' + df.date.dt.strftime('%Y-%m-%d')
        df['scenario_id'] = np.where(df.label == 1, 'synthetic', '')
        df.to_parquet(directory / 'user_day_features.parquet', index=False)
        write_json(directory / 'feature_groups.json', {'count': 'G1'}); data_manifest(directory)
        config = load(); config.update(seeds=[11], roll_min_train_days=60)
        generate(name, config, protocols=['S3'])
        c = resolved(name, 'S3', 'rf', 'smote', 11, overrides=dict(ablation='A5_months1', train_months=1,
            training_window_implementation=signature(), tuning_trials=1, bootstrap_n=10,
            model_params=dict(n_estimators=5, max_depth=3, n_jobs=1), search=dict(max_depth=[2, 3])))
        root = prepare(c)
        import json
        entry = json.loads((root / name / 'S3.json').read_text())[0]
        with np.load(root / name / entry['indices_file']) as variant, np.load(ROOT / 'splits' / name / 'S3_11_0.npz') as baseline:
            np.testing.assert_array_equal(variant['test'], baseline['test'])
            beginning = pd.Timestamp(entry['outer_training_start'])
            self.assertTrue((df.date.iloc[variant['fit']] > beginning).all())
            self.assertGreater(df.date.iloc[variant['fit']].max(), df.date.iloc[baseline['fit']].max())
            self.assertLess(df.date.iloc[variant['fit']].max() + pd.Timedelta(days=c['gap_days']), df.date.iloc[variant['val']].min())
        with runtime(c):
            rid = execute(c)
        self.assertTrue((ROOT / 'results' / name / 'runs' / rid / 'DONE').exists())
