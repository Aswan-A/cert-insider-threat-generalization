import unittest
import numpy as np
import pandas as pd
from src.alert_burden import update

class AlertBurdenTests(unittest.TestCase):
    def test_daily_exposure_and_cluster_copies(self):
        frame = pd.DataFrame(dict(user=['a', 'a', 'a', 'b', 'b'],
            date=pd.to_datetime(['2020-01-01', '2020-01-02', '2020-01-03', '2020-01-02', '2020-01-03']),
            y_score=[.9, .1, .1, .1, .1]))
        m = dict(policies={'T1': {'threshold': .5}}, headline_policy='T1', cluster_bootstrap_intervals={})
        update(frame, m, 40, 11)
        self.assertAlmostEqual(m['alerts_per_1000_users_per_day'], 1000 / 3, places=4)
        rng = np.random.RandomState(11); values = []
        for sample in rng.randint(0, 2, size=(40, 2)):
            blocks = []
            for copy, user in enumerate(sample):
                block = frame[frame.user == ['a', 'b'][user]].copy(); block['user'] = f'copy{copy}'; blocks.append(block)
            repeated = pd.concat(blocks); repeated['alert'] = repeated.y_score >= .5
            day = repeated.groupby('date').agg(alerts=('alert', 'sum'), users=('user', 'nunique'))
            values.append((day.alerts / day.users).mean() * 1000)
        expected = np.quantile(values, [.025, .975]); actual = m['cluster_bootstrap_intervals']['alerts_per_1000_users_per_day']
        np.testing.assert_allclose([actual['lo'], actual['hi']], expected, atol=1e-4)
