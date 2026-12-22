import argparse
import json
import traceback
from src.config import ROOT, load, marker, state
from src.run_one import resolved, execute, run_id

def grid(tier, cfg):
    scope = load(f'configs/grid_{tier}.yaml')
    datasets, protocols, imbalances = scope['datasets'], scope['protocols'], scope['imbalances']
    for dataset in datasets:
        for protocol in protocols:
            if protocol == 'S5':
                p = ROOT / 'splits' / dataset / 'S5.json'
                folds = sorted({v['fold'] for v in json.loads(p.read_text())}) if p.exists() else []
            else: folds = [0]
            for model in cfg['models']:
                for imbalance in imbalances:
                    if [protocol, imbalance] in scope.get('excluded', []): continue
                    for seed in cfg['seeds']:
                        for fold in folds: yield resolved(dataset, protocol, model, imbalance, seed, fold)

def run(tier, resume=True):
    cfg = load(); failures = 0
    for run_cfg in grid(tier, cfg):
        rid = run_id(run_cfg)
        try:
            execute(run_cfg, resume)
            import gc; gc.collect()
            import torch; torch.cuda.empty_cache()
        except OSError as exc:
            state('S10', f'tier {tier} stopped for output storage: {exc}', 'free space and rerun --resume')
            raise
        except Exception:
            failures += 1; log = ROOT / 'logs/failed_runs.jsonl'; log.parent.mkdir(exist_ok=True)
            with log.open('a', encoding='utf-8') as f: f.write(json.dumps(dict(run_id=rid, config=run_cfg, traceback=traceback.format_exc())) + '\n')
            state('S10', f'failed {rid}; traceback saved in logs/failed_runs.jsonl', f'continue {tier}; inspect failure before marking tier complete')
            print(traceback.format_exc(), flush=True)
    if failures: raise RuntimeError(f'{failures} runs failed; inspect logs/failed_runs.jsonl')
    marker('S10', tier, cfg, [ROOT / 'results'])
    state('S10', f'tier {tier} complete', 'aggregate results')

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--tier', choices=['P0', 'P1', 'P2', 'P3'], default='P0'); ap.add_argument('--resume', action='store_true')
    args = ap.parse_args(); run(args.tier, args.resume)
