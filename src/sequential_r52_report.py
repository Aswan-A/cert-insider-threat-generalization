"""Verified metrics and separate family reports for the 25-run sequential study."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score,f1_score,confusion_matrix
from src.config import ROOT,write_json
from src.run_one import run_id
from src.xgb_r42_report import table

DEST=ROOT/'reports/sequential_r52'
METRICS=['pr_auc','pr_auc_lift','roc_auc','f1','precision','recall','accuracy','fpr','mcc','balanced_acc',
         'recall_at_fpr1','recall_at_fpr0.1','user_recall','alerts_per_day','alerts_per_1000_users_per_day',
         'alerts_per_1000_user_days','mean_days_to_first_detection','train_s','infer_s_per_1k',
         'sampled_peak_process_rss_bytes','sampled_peak_device_used_bytes']
CONTEXT=['n_test','n_test_pos','n_test_users','n_test_insiders','prevalence','underpowered']


def write_csv(frame,path):
    """An open spreadsheet must not interrupt model training or lose new rows."""
    content=frame.to_csv(index=False).encode('utf-8')
    try:
        if path.exists() and path.read_bytes()==content:return
        path.write_bytes(content)
    except PermissionError:
        alternative=path.with_name(path.stem+'.latest.csv')
        alternative.write_bytes(content)
        write_json(path.with_suffix('.export_status.json'),dict(
            requested=path,current=alternative,reason='original CSV locked by another application'))


def audit(c,p,m,pred):
    assert c['imbalance']=='none' and c['dataset']=='r5.2' and not c.get('smoke')
    assert json.loads((p/'config.json').read_text())==c
    assert len(pred)==m['n_test'] and pred.unit_id.is_unique and np.isfinite(pred.y_score).all()
    assert int(pred.y_true.sum())==m['n_test_pos']
    if pred.y_true.nunique()==2:
        assert abs(average_precision_score(pred.y_true,pred.y_score)-m['pr_auc'])<1e-10
        assert abs(roc_auc_score(pred.y_true,pred.y_score)-m['roc_auc'])<1e-10
    headline='T2' if c['protocol']=='S3' else 'T1'
    assert m['headline_policy']==headline
    threshold=m['thresholds'][headline];threshold=np.inf if threshold is None else threshold
    predicted=pred.y_score>=threshold
    assert abs(f1_score(pred.y_true,predicted,zero_division=0)-m['f1'])<1e-10
    tn,fp,fn,tp=confusion_matrix(pred.y_true,predicted,labels=[0,1]).ravel()
    assert [int(tp),int(fp),int(fn),int(tn)]==[m[k] for k in ['tp','fp','fn','tn']]
    mark=DEST/'audits'/f'{p.name}.json'
    if not mark.exists():
        import joblib
        expected_features=json.loads((DEST/'feature_schema.json').read_text())['features']
        assert joblib.load(p/'preprocessing.joblib')['features']==expected_features,'Input schema changed from r4.2'
        test=set(pred.unit_id)
        for name in ['validation','calibration_random','calibration_temporal']:
            cal=pd.read_parquet(p/f'{name}_predictions.parquet',columns=['unit_id'])
            assert not test&set(cal.unit_id),'Test/calibration overlap'
        required=['preprocessing.joblib','best_params.json','detection_delays.parquet']
        if m['training_degenerate']:required+=['constant_diagnostic.joblib']
        elif c['model']=='xgb':required+=['model.ubj']
        elif c['model']=='rf':required+=['model.joblib']
        elif c['model']=='lstm_rf':required+=['encoder.pt','forest.joblib']
        else:required+=['model.pt']
        assert all((p/name).exists() for name in required)
        write_json(mark,dict(passed=True,run_id=p.name,metrics_recomputed=True,calibration_held_out=True,
                             model=c['model'],protocol=c['protocol'],seed=c['seed']))


def report(configs,figures=False):
    DEST.mkdir(parents=True,exist_ok=True)
    rows,intervals,thresholds,scenarios=[],[],[],[]
    for c in configs:
        p=ROOT/c['results']/'r5.2/runs'/run_id(c)
        if not (p/'DONE').exists():continue
        m=json.loads((p/'metrics.json').read_text());pred=pd.read_parquet(p/'predictions.parquet')
        audit(c,p,m,pred)
        if 'alert_exposure_normalisation' not in m:
            from src.alert_burden import update
            update(pred,m,c['bootstrap_n'],c['seed']);write_json(p/'metrics.json',m)
        base=dict(model=c['model'],protocol=c['protocol'],seed=c['seed'],run_id=p.name)
        context={k:m.get(k) for k in CONTEXT}
        rows.append({**base,**context,**{k:m.get(k) for k in METRICS},
                     **{k:m[k] for k in ['tp','fp','fn','tn','headline_policy']},
                     'train_n':m['audit']['train']['n'],'train_n_pos':m['audit']['train']['n_pos'],
                     'train_date_min':m['audit']['train']['date_min'],'train_date_max':m['audit']['train']['date_max']})
        for metric,ci in m['cluster_bootstrap_intervals'].items():
            intervals.append({**base,**context,'metric':metric,**ci})
        for name in ['T0','T1','T2','T3_fpr1','T3_fpr0.1','T4_oracle']:
            thresholds.append({**base,**context,**m['policies'][name],'policy':name,'threshold':m['thresholds'][name]})
        positive=pred[(pred.y_true==1)&pred.scenario_id.notna()].copy()
        positive['scenario_id']=positive.scenario_id.astype(str).str.split(';');positive=positive.explode('scenario_id')
        for name,g in positive.groupby('scenario_id'):
            scenarios.append({**base,'scenario':name,'n_positive_days':len(g),
                              'recall':float((g.y_score>=m['thresholds'][m['headline_policy']]).mean())})
    df=pd.DataFrame(rows);write_csv(df,DEST/'metrics_per_run.csv')
    for name,data in [('user_cluster_intervals',intervals),('threshold_policies',thresholds),('scenario_recall',scenarios)]:
        write_csv(pd.DataFrame(data),DEST/f'{name}.csv')
    if df.empty:return
    summary=df.groupby(['model','protocol']).agg(**{
        **{k+'_mean':(k,'mean') for k in METRICS},**{k+'_std':(k,'std') for k in METRICS},
        **{k:(k,'mean') for k in CONTEXT if k!='underpowered'},
        'n_seeds':('seed','nunique'),'underpowered':('underpowered','any')}).reset_index()
    write_csv(summary,DEST/'main_comparison.csv')
    effects=[]
    for model,g in df.groupby('model'):
        for metric in METRICS:
            a=g[g.protocol=='S1'][metric].dropna();b=g[g.protocol=='S3'][metric].dropna()
            if len(a) and len(b):effects.append(dict(model=model,metric=metric,contrast='difference_of_protocol_means',
                                                    gap=float(a.mean()-b.mean()),n_random=len(a),n_temporal=len(b)))
            paired=g.pivot(index='seed',columns='protocol',values=metric)
            if all(k in paired for k in ['S1','S3']):
                for seed,r in paired[['S1','S3']].dropna().iterrows():
                    effects.append(dict(model=model,metric=metric,contrast='matched_seed',gap=r.S1-r.S3,seed=seed,
                                        n_random=1,n_temporal=1))
    write_csv(pd.DataFrame(effects),DEST/'temporal_gaps.csv')
    for model,g in df.groupby('model'):
        directory=DEST/model;directory.mkdir(exist_ok=True)
        write_csv(g,directory/'metrics_per_run.csv')
        write_csv(summary[summary.model==model],directory/'summary.csv')
        write_json(directory/'completion.json',dict(completed=len(g),expected=5,complete=len(g)==5,verified=True))
    complete=len(df)==len(configs)
    write_json(DEST/'completion.json',dict(complete=complete,completed=len(df),expected=len(configs),
                                          all_completed_runs_verified=True,full_original_plan_complete=False))
    data_context=json.loads((DEST/'dataset_context.json').read_text())
    text='# Temporal evaluation of five model families on CERT r5.2\n\n'
    text+=f'**Status: {len(df)}/{len(configs)} completed and verified runs.** '+('Final reduced-study manuscript.' if complete else 'Interim results; pending families are not assigned scores.')+'\n\n'
    text+='## Abstract\n\nWe compare Random Forest, CUDA XGBoost, LSTM, GRU and a frozen LSTM-encoder/Random-Forest hybrid on CERT r5.2. Random-overlap evaluation uses three seeds, and chronological evaluation uses two model seeds with identical partitions. All families retain the natural class imbalance. We report ranking and validation-calibrated operating metrics, temporal contrasts, user-cluster intervals and costs. The study is exploratory and budget constrained.\n\n'
    text+='## 1. Introduction\n\nThe central question is whether performance measured using random train/test splitting transfers to later activity. The two protocols differ in chronology and prevalence, so their difference is not automatically evidence of leakage. Actor composition, observable histories, threshold calibration and concept drift also matter.\n\n'
    text+='## 2. Related work\n\nThe previously verified related-work records are retained in `reports/literature_sources.csv`; they include supervised recurrent, autoencoder, tree and hybrid approaches. These are representative model families rather than exact reproductions. Published scores with different experimental units, CERT releases or split definitions are not matched benchmarks. The earlier XGBoost ablations remain supplementary results under a different configuration.\n\n'
    text+='## 3. Dataset and features\n\nThe dataset sizes, dates and positive-day count are recorded in `dataset_context.json`. All models use the exact ordered feature columns saved by the completed r4.2 runs; additional r5.2-specific raw fields are excluded from model inputs. Labels use exact source/event answer matches. G1 contains daily activities, G2 strictly past-only history, and G3 personality and causal monthly directory context. Identifiers, incident-owner metadata and labels are not model inputs. Month-start directory availability is an explicit assumption.\n\n'
    text+=f'Prepared data: {data_context["user_days"]:,} user-days, {data_context["users"]:,} users, {data_context["positive_days"]:,} positive days, {data_context["date_min"]} through {data_context["date_max"]}.\n\n'
    text+='## 4. Methods and evaluation\n\nS1 retains the original seed-specific random splits for seeds 11/22/33. S3 uses the original chronological split, seven-day purge, and seed-11 fit/validation/calibration/test rows for both model seeds 11/22. Neither the random calibration reservation nor fitting rows change between S3 seeds. The frozen split files and their digest are recorded in the manifest. Preprocessing is fitted only to fitting rows. No class weights, resampling or majority downsampling are used, including in either stage of the hybrid.\n\n'
    text+='Fixed budgets replace hyperparameter search: 200-tree forests/boosters; LSTM/GRU have one 64-unit layer, dropout 0.1 and AdamW learning rate 0.001. Neural training uses 14-day windows, AMP, batch 512, at most eight epochs and validation-AP early stopping with patience three. The hybrid freezes its supervised LSTM encoder before fitting a 200-tree forest. RF uses CPU; boosted and recurrent training uses the RTX 3050 6 GB. All runs execute sequentially. Exact parameters, environment, fitted preprocessing, models, predictions and neural epoch checkpoints are saved.\n\n'
    text+='Average precision is labelled PR-AUC; PR-AUC lift divides AP by test prevalence. S1 headlines use random-calibration F1 thresholds (T1); S3 uses temporal-calibration F1 thresholds (T2). T0 is 0.5; T3 thresholds target 1% and 0.1% FPR on negative temporal calibration data; T4 is a test oracle reported only as a diagnostic. User-cluster confidence intervals use 200 resamples with fixed chosen thresholds. Seed means and standard deviations describe model/split variability and are distinct from user-cluster intervals. Two/three seeds do not support strong significance claims.\n\n'
    text+='## 5. Results\n\n'+table(summary,['model','protocol','n_seeds','pr_auc_mean','pr_auc_std','pr_auc_lift_mean','f1_mean','precision_mean','recall_mean','roc_auc_mean','n_test','n_test_pos','n_test_users','n_test_insiders','prevalence','underpowered'])+'\n\n'
    text+='Context counts in this summary are seed means; exact context, confusion matrices and costs appear in the per-run files. No incomplete family is treated as a complete five-run comparison. Both the difference of three-seed/two-seed protocol means and the two available matched-seed differences are saved. Matched seeds do not make the different protocols share test units.\n\n'
    text+='## 6. Threshold and operational diagnostics\n\nThe saved-score policy table reports threshold transfer without retraining. Additional outputs include low-FPR recall, ROC-AUC, MCC, balanced accuracy, prevalence-adjusted AP lift, known-insider user recall, detection delays, scenario recall and daily alert burden normalized by observed tested-user exposure. Conditional mean detection delay excludes undetected actors, which remain in the recall denominator. Costs distinguish training from inference per 1,000 rows; device sampling includes display/other allocations. Fewer than ten positive test units or three known insiders is flagged underpowered.\n\n'
    text+='## 7. Limitations\n\nThe no-balancing choice and all training settings were frozen from the completed r4.2 study before evaluating r5.2; no r5.2 test scores select settings. It does not demonstrate that no balancing is optimal for neural families. Natural imbalance may yield low recall at a 0.5 threshold; held-out calibration policies are reported rather than silently adding weights. Eight epochs may limit neural convergence. Seed counts are small and unequal; threshold uncertainty and between-organization variability are not captured by the fixed-threshold user bootstrap. The synthetic CERT data and directory-availability assumption limit deployment claims. User-disjoint protocols, SMOTEENN, full rolling trajectories, additional units and other releases are outside this expressly reduced batch.\n\n'
    text+='## 8. Conclusion and reproducibility\n\nThe study isolates a practical temporal comparison using a common dataset, feature family and natural imbalance across five models. Final interpretation must consider prevalence, actor coverage, threshold policy and uncertainty alongside AP/F1. Run `myenv/Scripts/python.exe -m src.bootstrap -m src.sequential_r52` to resume only missing runs and incomplete neural epochs. Configuration, manifest, scope, per-family summaries and verified predictions identify every reported result.\n'
    bibliography=ROOT/'reports/literature_sources.csv'
    if bibliography.exists():
        references=pd.read_csv(bibliography).fillna('')
        text+='\n## References and source verification\n\n'
        text+=table(references,['doi','title','family','dataset','status'])+'\n\n'
        text+='Source URLs and comparability limitations are recorded in the accompanying literature CSV. No unavailable numerical result is inferred.\n'
    (DEST/'paper.md').write_text(text,encoding='utf-8')
    if figures:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        dest=DEST/'figures';dest.mkdir(exist_ok=True)
        for metric in ['pr_auc','pr_auc_lift','f1','recall','user_recall']:
            means=summary.pivot(index='model',columns='protocol',values=metric+'_mean')
            errors=summary.pivot(index='model',columns='protocol',values=metric+'_std').fillna(0)
            ax=means.plot.bar(yerr=errors,capsize=3,figsize=(8,5))
            ax.set_title('r5.2: natural imbalance\nS1: three seeds; S3: two fixed-split seeds; bars show SD')
            ax.set_ylabel(metric);plt.tight_layout();plt.savefig(dest/f'{metric}.png',dpi=160);plt.savefig(dest/f'{metric}.pdf');plt.close()
