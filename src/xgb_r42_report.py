"""Evidence-only outputs for the reduced XGBoost study; no full-plan markers."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.config import ROOT, write_json
from src.run_one import run_id

DEST = ROOT / 'reports/xgb_r42_day'
METRICS = ['pr_auc', 'pr_auc_lift', 'roc_auc', 'f1', 'precision', 'recall',
           'recall_at_fpr1', 'recall_at_fpr0.1', 'accuracy', 'fpr', 'mcc',
           'balanced_acc', 'user_recall', 'alerts_per_day', 'alerts_per_1000_user_days',
           'alerts_per_1000_users_per_day', 'mean_days_to_first_detection',
           'train_s', 'infer_s_per_1k', 'sampled_peak_process_rss_bytes', 'sampled_peak_device_used_bytes',
           'tp', 'fp', 'fn', 'tn']
CONTEXT = ['n_test', 'n_test_pos', 'n_test_users', 'n_test_insiders', 'prevalence', 'underpowered']


def table(df, columns):
    if df.empty: return 'Pending completed experiments.'
    columns = [c for c in columns if c in df]
    def cell(value):
        if pd.isna(value): return 'NA'
        if isinstance(value, (float, np.floating)): return f'{value:.4f}'
        return str(value).replace('|', '\\|')
    lines = ['| '+' | '.join(columns)+' |', '| '+' | '.join(['---']*len(columns))+' |']
    lines.extend('| '+' | '.join(cell(value) for value in row)+' |'
                 for row in df[columns].itertuples(index=False, name=None))
    return '\n'.join(lines)


def drift_diagnostics(configs):
    """Posthoc distribution diagnostics; never used to select parameters."""
    from scipy.stats import ks_2samp
    from src.shared import load_table
    c=next(c for c in configs if c['ablation']=='core' and c['protocol']=='S3' and c['seed']==11)
    df,features=load_table(ROOT/c['processed']/c['dataset']/'user_day_features.parquet')
    groups=json.loads((ROOT/c['processed']/c['dataset']/'feature_groups.json').read_text())
    features=[f for f in features if groups[f] in c['feature_groups']]
    split=next(s for s in json.loads((ROOT/'splits/r4.2/S3.json').read_text()) if s['seed']==11)
    with np.load(ROOT/'splits/r4.2'/split['indices_file']) as ids:fit,test=ids['fit'],ids['test']
    rows=[]
    for feature in features:
        a=df[feature].iloc[fit].to_numpy();b=df[feature].iloc[test].to_numpy()
        bins=np.unique(np.r_[-np.inf,np.quantile(a,np.linspace(0,1,11))[1:-1],np.inf])
        p=np.histogram(a,bins)[0]+.5;q=np.histogram(b,bins)[0]+.5
        p=p/p.sum();q=q/q.sum()
        ks=ks_2samp(a,b)
        rows.append(dict(feature=feature,group=groups[feature],psi=float(np.sum((q-p)*np.log(q/p))),
                         ks_statistic=float(ks.statistic),ks_p_descriptive=float(ks.pvalue)))
    pd.DataFrame(rows).sort_values('psi',ascending=False).to_csv(DEST/'feature_drift.csv',index=False)
    write_json(DEST/'dataset_context.json',dict(user_days=len(df),users=df.user.nunique(),
              positive_days=int(df.label.sum()),dates=[str(df.date.min()),str(df.date.max())],
              fit_user_days=len(fit),test_user_days=len(test),diagnostic='S3 seed11 posthoc; KS p-values unadjusted, descriptive only'))


def report(configs, figures=False):
    DEST.mkdir(parents=True, exist_ok=True)
    rows, policies, scenarios, monthly, cis, importance = [], [], [], [], [], []
    for c in configs:
        p = ROOT / c['results'] / c['dataset'] / 'runs' / run_id(c)
        if not (p / 'DONE').exists(): continue
        m = json.loads((p / 'metrics.json').read_text())
        pred = pd.read_parquet(p / 'predictions.parquet')
        from src.alert_burden import update
        if 'alert_exposure_normalisation' not in m:
            update(pred, m, c['bootstrap_n'], c['seed'])
            write_json(p / 'metrics.json', m)
        base = dict(run_id=p.name, protocol=c['protocol'], seed=c['seed'], fold=c['fold'],
                    ablation=c['ablation'], imbalance=c['imbalance'])
        context = {k: m.get(k) for k in CONTEXT}
        rows.append(dict(base, **context, **{k: m.get(k) for k in METRICS},
                         headline_policy=m['headline_policy'], threshold=m['threshold'],
                         tuning_trials_completed=m['tuning_trials_completed'],
                         train_n=m['audit']['train']['n'], train_n_pos=m['audit']['train']['n_pos'],
                         train_n_insiders=m['audit']['train']['n_insiders'],
                         train_date_min=m['audit']['train']['date_min'],train_date_max=m['audit']['train']['date_max']))
        for metric, interval in m['cluster_bootstrap_intervals'].items():
            cis.append(dict(base, **context, metric=metric, **interval))
        for name in ['T0', 'T1', 'T2', 'T3_fpr1', 'T3_fpr0.1', 'T4_oracle']:
            policies.append({**base, **context, **m['policies'][name], 'policy':name,
                             'threshold':m['thresholds'][name]})
        if c['ablation']=='core':
            flagged = pred[(pred.y_true==1) & pred.scenario_id.notna()].copy()
            flagged['scenario_id'] = flagged.scenario_id.astype(str).str.split(';')
            flagged = flagged.explode('scenario_id')
            for scenario, g in flagged.groupby('scenario_id'):
                scenarios.append(dict(base, scenario=scenario, n_positive_days=len(g),
                                      recall=float((g.y_score>=m['threshold']).mean())))
            pred['month'] = pd.to_datetime(pred.date).dt.strftime('%Y-%m')
            from src.shared import ranking_metrics
            for month, g in pred.groupby('month'):
                monthly.append({**base, **ranking_metrics(g.y_true.to_numpy(),g.y_score.to_numpy()),
                                'month':month, 'n_test':len(g), 'n_positive':int(g.y_true.sum())})
            if c['seed']==11 and c['protocol'] in ['S1','S3']:
                import joblib
                from xgboost import XGBClassifier
                model = XGBClassifier(); model.load_model(p / 'model.ubj')
                feats = joblib.load(p / 'preprocessing.joblib')['features']
                importance.extend(dict(protocol=c['protocol'], feature=f, importance=float(v))
                                  for f,v in zip(feats,model.feature_importances_))
    df = pd.DataFrame(rows)
    df.to_csv(DEST / 'metrics_per_run.csv', index=False)
    for name, data in [('threshold_policies',policies), ('scenario_recall',scenarios),
                       ('monthly_metrics',monthly), ('user_cluster_intervals',cis), ('feature_importance',importance)]:
        pd.DataFrame(data).to_csv(DEST / f'{name}.csv',index=False)
    if df.empty: return
    core = df[df.ablation=='core']
    summary = core.groupby('protocol').agg(**{
        **{metric+'_mean':(metric,'mean') for metric in METRICS},
        **{metric+'_std':(metric,'std') for metric in METRICS},
        **{k:(k,'mean') for k in CONTEXT if k!='underpowered'},
        **{k+'_min':(k,'min') for k in CONTEXT if k!='underpowered'},
        **{k+'_max':(k,'max') for k in CONTEXT if k!='underpowered'},
        'n_seeds':('seed','nunique'), 'underpowered':('underpowered','any')}).reset_index()
    summary.to_csv(DEST / 'main_comparison.csv',index=False)
    gaps=[]
    for metric in METRICS:
        for _, group in core.groupby('seed'):
            s=group.set_index('protocol')
            for a,b,label in [('S1','S3','temporal'),('S1','S2','identity'),('S1','S4','combined')]:
                if a in s.index and b in s.index:
                    gaps.append(dict(seed=group.seed.iloc[0],effect=label,metric=metric,
                                     delta=s.loc[a,metric]-s.loc[b,metric],
                                     underpowered=bool(s.loc[a,'underpowered'] or s.loc[b,'underpowered'])))
            if all(k in s.index for k in ['S1','S2','S3','S4']):
                gaps.append(dict(seed=group.seed.iloc[0],effect='interaction',metric=metric,
                                 delta=(s.loc['S1',metric]-s.loc['S3',metric])-(s.loc['S2',metric]-s.loc['S4',metric]),
                                 underpowered=bool(s.underpowered.any())))
    gap = pd.DataFrame(gaps);gap.to_csv(DEST/'split_effects_per_seed.csv',index=False)
    if not gap.empty:
        gap.groupby(['effect','metric']).agg(delta_mean=('delta','mean'),delta_std=('delta','std'),
                                             n_pairs=('delta','count'),underpowered=('underpowered','any')).reset_index().to_csv(
                                                 DEST/'split_effect_summary.csv',index=False)
    ablations=[]
    for _, r in df[df.ablation!='core'].iterrows():
        reference=core[(core.protocol==r.protocol)&(core.seed==r.seed)]
        if reference.empty: continue
        for metric in METRICS:
            ablations.append(dict(protocol=r.protocol,ablation=r.ablation,imbalance=r.imbalance,seed=r.seed,
                                  metric=metric,value=r[metric],baseline=reference.iloc[0][metric],
                                  delta=r[metric]-reference.iloc[0][metric],underpowered=r.underpowered,
                                  **{k:r[k] for k in CONTEXT if k!='underpowered'}))
    abl=pd.DataFrame(ablations);abl.to_csv(DEST/'ablation_effects.csv',index=False)
    paired=[]
    for (ablation,imbalance), g in df[(df.seed==11)&df.protocol.isin(['S1','S3'])].groupby(['ablation','imbalance']):
        s=g.set_index('protocol')
        if not all(k in s.index for k in ['S1','S3']):continue
        for metric in ['pr_auc','pr_auc_lift','f1','user_recall']:
            paired.append(dict(ablation=ablation,imbalance=imbalance,metric=metric,
                               random=s.loc['S1',metric],temporal=s.loc['S3',metric],
                               gap=s.loc['S1',metric]-s.loc['S3',metric],
                               underpowered=bool(s.underpowered.any())))
    pd.DataFrame(paired).to_csv(DEST/'ablation_leakage_gaps.csv',index=False)
    complete=len(df)==len(configs)
    text='# Leakage-aware evaluation of XGBoost on CERT r4.2\n\n'
    text+=f'**Status: {len(df)}/{len(configs)} experiments complete. '+('Final reduced-study results.' if complete else 'Interim manuscript; numerical tables remain partial.')+'**\n\n'
    text+='## Abstract\n\nWe evaluate CUDA XGBoost on the full prepared CERT r4.2 user-day dataset using random, user-disjoint, chronological, and combined holdouts. '
    text+='We distinguish ranking performance from validation-calibrated operating performance, quantify variability over three core seeds, and examine feature groups, balancing, training age, purge gaps, validation choice and deliberately contaminated scaling. '
    text+='This is a reduced study; it does not claim completion of the original five-family, three-dataset grid.\n\n'
    text+='## 1. Introduction\n\nRandom splits can share users and nearby periods between training and test, whereas chronological and unseen-user evaluations address different deployment questions. We report temporal, identity, combined and interaction contrasts. A difference between protocols is not by itself proof of leakage: prevalence, actor coverage and drift also differ.\n\n'
    text+='## 2. Related work\n\nThe project bibliography and source-verification notes are retained in `reports/literature_sources.csv`. The AICCSA 2025 program lists *A Scalable Framework for Insider Threat Detection: Session Modelling and Class Balancing with XGBoost* (DOI 10.1109/AICCSA66935.2025.11315452). Its title motivates a representative boosted-tree family; the source notes do not establish numerical results or a matched CERT release. This implementation uses user-days rather than reproducing that session pipeline. Published figures from other models, datasets or splits are contextual, and this manuscript makes no superiority claim against those sources.\n\n'
    text+='## 3. Data and features\n\nCERT r4.2 contains 501,000 prepared user-days from 1,000 users, including 986 positive days. Labels match exact source/event answer identifiers. G1 contains activity counts; G2 contains strictly past-only daily histories; G3 contains personality and causal monthly directory context; G4 adds past peer context. Metadata identifiers and labels are excluded from inputs. Monthly directory availability at month start is an explicit assumption.\n\n'
    text+='## 4. Experimental design\n\nS1 is random overlap, S2 user disjoint, S3 chronological with a seven-day purge, and S4 chronological plus user disjoint. Saved original splits are preserved. Three core seeds (11,22,33) assess variability; ablations use seed 11. One final S5 fold is descriptive. All training rows are retained. Standardisation is fitted on training rows and SMOTE is applied only to training, targeting a 0.1 minority/majority ratio.\n\n'
    text+='Baseline XGBoost uses CUDA histogram trees: 200 trees, depth 5, learning rate 0.05, row/column sampling 0.8 and 128 bins. Parameters are fixed, rather than selected from test performance. A10 alone compares three depth candidates using random three-fold CV versus temporal validation. Threshold policies are T0=0.5, T1=random calibration F1, T2=temporal calibration F1, T3=temporal negative-calibration FPR targets and T4=test oracle. T4 is explicitly diagnostic and is never a deployable score. Chronological runs headline T2; random runs headline T1.\n\n'
    text+='Every run saves model, preprocessing, calibration/test predictions, split context, cost, detection delays and 200-resample user-cluster intervals. Core means/std describe seed variability; three seeds and single-seed ablations do not support strong significance claims. User-cluster intervals and seed variability have different interpretations. Fewer than ten positive test units or three known insiders is flagged underpowered.\n\n'
    text+='## 5. Results\n\n'+table(summary,['protocol','n_seeds','pr_auc_mean','pr_auc_lift_mean','roc_auc_mean','f1_mean','precision_mean','recall_mean','user_recall_mean','n_test','n_test_pos','n_test_users','n_test_insiders','prevalence','underpowered'])+'\n\n'
    if complete:
        s=summary.set_index('protocol')
        text+=f'The mean random-split AP is {s.loc["S1","pr_auc_mean"]:.4f}, versus {s.loc["S3","pr_auc_mean"]:.4f} for chronological evaluation (random-minus-temporal difference {s.loc["S1","pr_auc_mean"]-s.loc["S3","pr_auc_mean"]:.4f}). '
        text+=f'The corresponding mean F1 scores are {s.loc["S1","f1_mean"]:.4f} and {s.loc["S3","f1_mean"]:.4f}. '
        text+=f'User-disjoint mean AP is {s.loc["S2","pr_auc_mean"]:.4f}; this evaluates different users and also changes actor composition. '
        text+='These comparisons use their respective held-out calibration policies; prevalence and known-actor counts are provided above. Underpowered cells remain descriptive.\n\n'
    text+='Test-context counts/prevalence in the summary table are means across the listed seeds; exact counts and ranges appear in the CSVs. Detailed operating metrics, FPR-constrained recall, MCC, balanced accuracy, user-cluster intervals, threshold policies, actor detection delay, monthly/scenario results and cost are supplied in the accompanying CSV files. PR-AUC is average precision, not trapezoidal PR integration. Lift divides average precision by test prevalence. Alert burden uses the observed tested-user exposure on each day. Training time covers the current invocation search/final fit; it excludes preparation, test evaluation and report generation. GPU sampled usage includes display/other allocations, not just the model.\n\n'
    text+='## 6. Ablations and diagnostics\n\n'+table(abl[abl.metric=='pr_auc'] if not abl.empty else abl,['protocol','ablation','imbalance','value','baseline','delta','n_test_pos','n_test_insiders','underpowered'])+'\n\n'
    text+='Feature and imbalance ablations include both S1 and S3 so changes to the random-minus-temporal gap can be inspected. A5 restricts the outer chronological training window before calibration is carved and keeps the original test fixed. A6 fits scaling to the full dataset only as a labelled contaminated diagnostic. A7 recomputes zero/fourteen-day purge variants. XGBoost trees should be largely invariant to affine scaling; clipping can affect this behavior, so A6 should be interpreted cautiously. A10 uses the same search candidates and records the additional CV cost. Feature importance describes fitted trees, not causal feature effects. Posthoc S3 feature PSI and KS statistics describe train/test distribution change; their unadjusted KS p-values are not significance claims.\n\n'
    text+='## 7. Discussion and limitations\n\nThis budget removes the ten-seed exhaustive grid, SMOTEENN, the full rolling trajectory, event/session units, cross-release replication and all other model families. Neural sequence-window, hybrid and autoencoder ablations are outside this XGBoost-only task. Three seeds provide limited uncertainty; overlapping users/seeds are not independent deployments. Rare positive actors can make chronological cells underpowered. CERT is synthetic organizational activity, and feature/label availability differs from production. No statistically significant improvement or real-world security effectiveness is claimed. Earlier 30-trial runs remain separate supplementary artifacts and are not pooled with this fixed-budget study.\n\n'
    text+='## 8. Conclusion and reproducibility\n\nThe reduced pipeline provides matched XGBoost protocol contrasts and focused ablations without downsampling the primary dataset. Numerical conclusions require the completed tables and their uncertainty/context. Run `myenv/Scripts/python.exe -m src.bootstrap -m src.xgb_r42_day` to resume only missing configurations. The immutable manifest, scope, logs and environment metadata identify the experiment. Keep the laptop powered and awake during training.\n'
    (DEST/'paper.md').write_text(text,encoding='utf-8')
    write_json(DEST/'completion.json',dict(complete=complete,completed=len(df),expected=len(configs),
                                         full_original_plan_complete=False,model='xgb',dataset='r4.2'))
    if figures:
        drift_diagnostics(configs)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        figdir=DEST/'figures';figdir.mkdir(exist_ok=True)
        def save(name):
            plt.tight_layout();plt.savefig(figdir/f'{name}.png',dpi=170);plt.savefig(figdir/f'{name}.pdf');plt.close()
        for metric in ['pr_auc','f1','pr_auc_lift']:
            fig,ax=plt.subplots(figsize=(7,4))
            ax.bar(summary.protocol,summary[metric+'_mean'],yerr=summary[metric+'_std'].fillna(0),capsize=4)
            for i,r in summary.iterrows():
                if r.underpowered:ax.patches[i].set_hatch('///')
            ax.set_ylabel(metric);ax.set_title('XGBoost on CERT r4.2\nMean ± seed SD; hatched cells are underpowered')
            save(metric+'_protocols')
        if not abl.empty:
            a=abl[(abl.protocol=='S3')&(abl.metric=='pr_auc')]
            fig,ax=plt.subplots(figsize=(10,5));ax.barh(a.ablation,a.delta);ax.axvline(0,color='black');ax.set_xlabel('Temporal AP change vs matched seed-11 baseline');save('ablation_ap')
        policy=pd.DataFrame(policies)
        a=policy[(policy.protocol=='S3')&(policy.ablation=='core')]
        if not a.empty:
            fig,ax=plt.subplots(figsize=(8,4));a.groupby('policy').f1.mean().plot.bar(ax=ax);ax.set_ylabel('Mean F1');ax.set_title('Temporal threshold transfer; T4 oracle diagnostic only');save('threshold_transfer')
        a=pd.DataFrame(importance)
        if not a.empty:
            v=a.pivot(index='feature',columns='protocol',values='importance').fillna(0)
            v.loc[v.sum(axis=1).nlargest(15).index].plot.barh(figsize=(9,6));save('feature_importance')
        from sklearn.metrics import precision_recall_curve, roc_curve
        for kind in ['pr','roc']:
            fig,ax=plt.subplots(figsize=(6,5))
            for c in configs:
                if c['ablation']!='core' or c['seed']!=11 or c['protocol'] not in ['S1','S3']:continue
                p=ROOT/c['results']/c['dataset']/'runs'/run_id(c)
                if not (p/'DONE').exists():continue
                g=pd.read_parquet(p/'predictions.parquet')
                if g.y_true.nunique()<2:continue
                if kind=='pr':
                    precision,recall,_=precision_recall_curve(g.y_true,g.y_score);ax.plot(recall,precision,label=c['protocol'])
                else:
                    fpr,tpr,_=roc_curve(g.y_true,g.y_score);ax.plot(fpr,tpr,label=c['protocol'])
            ax.set_xlabel('Recall' if kind=='pr' else 'False positive rate');ax.set_ylabel('Precision' if kind=='pr' else 'True positive rate')
            ax.set_title('Seed 11 held-out curves\nAP depends on test prevalence');ax.legend();save(kind+'_curves')
