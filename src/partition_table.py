"""Date ranges and support of the frozen partitions (fit, validation, calibration, test, refit); reads splits only."""
import numpy as np
import pandas as pd

from src.config import ROOT
from src.oneday_robustness import read
from src.scenario_generalization import entry
from src.xgb_r42_report import table

DEST = ROOT / 'reports/revision_study'


def main():
    rows = []
    for dataset in ['r4.2', 'r5.2']:
        folder = ROOT / entry(dataset, 'xgb', 'S1', 11)['config']['split_root'] / dataset
        df = pd.read_parquet(ROOT / f'data/processed/{dataset}/user_day_features.parquet', columns=['unit_id', 'user', 'date', 'label'])
        assert np.array_equal(pd.read_parquet(folder / 'unit_ids.parquet').unit_id.values, df.unit_id.values)
        date, y, user = pd.to_datetime(df.date).to_numpy(), df.label.to_numpy(), df.user.to_numpy()
        for protocol in ['S1', 'S3']:
            e = next(x for x in read(folder / f'{protocol}.json') if x['seed'] == 11)
            with np.load(folder / e['indices_file']) as z: parts = {k: z[k].astype(int) for k in z.files}
            with np.load(ROOT / 'splits/revision_refit' / dataset / e['indices_file']) as z: parts['refit'] = z['fit'].astype(int)
            for name in ['fit', 'val', 'val_random', 'val_temporal', 'test', 'refit']:
                ix = parts[name]
                rows.append(dict(dataset=dataset, protocol=protocol, part=name, first=str(date[ix].min())[:10], last=str(date[ix].max())[:10],
                                 rows=len(ix), positive_days=int(y[ix].sum()), positive_users=int(len(np.unique(user[ix][y[ix] == 1])))))
            overlap = {f'{a}&{b}': int(len(np.intersect1d(parts[a], parts[b]))) for a, b in
                       [('fit', 'val'), ('fit', 'val_random'), ('fit', 'val_temporal'), ('val', 'val_random'), ('val', 'val_temporal'),
                        ('val_random', 'val_temporal'), ('refit', 'test')]}
            print(dataset, protocol, overlap)
    t = pd.DataFrame(rows)
    t.to_csv(DEST / 'partition_table.csv', index=False)
    (DEST / 'PARTITIONS.md').write_text('# Frozen partitions, seed 11 (refit = complete outer training partition)\n\n' +
                                        table(t, list(t.columns)) + '\n', encoding='utf-8')
    print(t.to_string(index=False))


if __name__ == '__main__':
    main()
