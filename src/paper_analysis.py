"""Read-only post-training analysis of the 97 saved runs."""
import argparse
import hashlib
import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score
from src.config import ROOT, write_json
from src.oneday_robustness import read, output, baseline
from src.sequential_r42_report import write_csv
from src.xgb_r42_report import table

DEST=ROOT/'reports/paper_analysis'
METRICS=['pr_auc','precision','recall','f1','accuracy']


def state(stage, **extra):
    write_json(DEST/'status.json',dict(stage=stage,updated=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),**extra))


def registry():
    records={}
    for dataset in ['r4.2','r5.2']:
        for e in baseline(dataset):records[e['run_id']]=e
    for path in ['reports/oneday_robustness/manifest.json','reports/user_disjoint/manifest.json']:
        for e in read(ROOT/path): records[e['run_id']]=e
    assert len(records)==97
    assert all((output(e['config'])/'DONE').exists() for e in records.values())
    return records


def hashes(records):
    return {str((output(e['config'])/name).relative_to(ROOT)):hashlib.sha256((output(e['config'])/name).read_bytes()).hexdigest()
            for e in records.values() for name in ['config.json','metrics.json','predictions.parquet','DONE']}


def load(e):
    return pd.read_parquet(output(e['config'])/'predictions.parquet'),read(output(e['config'])/'metrics.json')


class WeightedScores:
    def __init__(self,y,s,codes,threshold):
        self.y=np.asarray(y,dtype=float);self.s=np.asarray(s);self.codes=codes
        self.order=np.argsort(-self.s,kind='stable')
        self.ends=np.r_[np.flatnonzero(np.diff(self.s[self.order])),len(y)-1]
        self.hit=self.s>=threshold
    def calculate(self,counts):
        w=counts[self.codes];p=np.dot(w,self.y);n=w.sum()-p
        if not p or not n:return None
        a=np.cumsum((w*self.y)[self.order])[self.ends]
        b=np.cumsum((w*(1-self.y))[self.order])[self.ends]
        precision=np.divide(a,a+b,out=np.zeros_like(a),where=a+b>0)
        ap=np.dot(np.diff(np.r_[0.,a/p]),precision)
        tp=np.dot(w,self.y*self.hit);fp=np.dot(w,(1-self.y)*self.hit);fn=p-tp
        return np.array([ap,tp/(tp+fp) if tp+fp else 0.,tp/p,2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,(tp+n-fp)/(p+n)])


def self_check():
    # Verify frequency weights against sklearn, including score ties and zero weights.
    rng=np.random.RandomState(14);tests=0
    for _ in range(30):
        y=np.r_[np.zeros(18),np.ones(6)];s=rng.randint(0,5,len(y))/4
        codes=np.repeat(np.arange(6),4);counts=rng.randint(0,4,6);w=counts[codes]
        scorer=WeightedScores(y,s,codes,.5);actual=scorer.calculate(counts)
        if actual is None:continue
        indices=np.repeat(np.arange(len(y)),w.astype(int))
        yy,ss=y[indices],s[indices];hit=ss>=.5
        from sklearn.metrics import precision_score,recall_score,accuracy_score
        expected=[average_precision_score(yy,ss),precision_score(yy,hit,zero_division=0),recall_score(yy,hit),
                  f1_score(yy,hit),accuracy_score(yy,hit)]
        assert np.allclose(actual,expected,atol=1e-12)
        tests+=1
    return tests


def paired(a,b,threshold_a,threshold_b,n_boot,seed,meta):
    # Exact alignment is mandatory; join only explicitly for the matched-cohort diagnostic.
    assert a.unit_id.is_unique and b.unit_id.is_unique
    assert np.array_equal(a.unit_id.values,b.unit_id.values)
    for col in ['user','date','y_true']:assert np.array_equal(a[col].values,b[col].values)
    codes,users=pd.factorize(a.user);y=a.y_true.to_numpy()
    sa=WeightedScores(y,a.y_score.to_numpy(),codes,threshold_a)
    sb=WeightedScores(y,b.y_score.to_numpy(),codes,threshold_b)
    ones=np.ones(len(users));point_a=sa.calculate(ones);point_b=sb.calculate(ones)
    assert point_a is not None and point_b is not None
    assert np.isclose(point_a[0],average_precision_score(y,a.y_score),atol=1e-12)
    assert np.isclose(point_b[0],average_precision_score(y,b.y_score),atol=1e-12)
    rng=np.random.RandomState(seed);draws=[]
    for _ in range(n_boot):
        counts=np.bincount(rng.randint(0,len(users),len(users)),minlength=len(users))
        x,z=sa.calculate(counts),sb.calculate(counts)
        if x is not None and z is not None:draws.append(x-z)
    assert draws
    values=np.asarray(draws);result=[]
    for i,metric in enumerate(METRICS):
        lo,hi=np.quantile(values[:,i],[.025,.975])
        result.append(dict(**meta,metric=metric,value_a=point_a[i],value_b=point_b[i],difference=point_a[i]-point_b[i],
            ci_lo=lo,ci_hi=hi,valid_resamples=len(draws),requested_resamples=n_boot,users=len(users),
            positive_users=int(a.loc[a.y_true==1,'user'].nunique()),positive_days=int(y.sum()),n_test=len(y),
            interval_excludes_zero=bool(lo>0 or hi<0),bootstrap_seed=seed))
    return result


def threshold(m):
    t=m['thresholds'][m['headline_policy']]
    return np.inf if t is None else t


def run(n_boot):
    DEST.mkdir(parents=True,exist_ok=True);state('checking_saved_runs')
    records=registry();before=hashes(records);write_json(DEST/'input_hashes.json',before)
    tests=self_check();rows=[]
    def save(values,name):write_csv(pd.DataFrame(values),DEST/name)
    sources=read(ROOT/'reports/user_disjoint/manifest.json')
    core=[e for e in sources if e['kind'] in ['baseline','user_disjoint']]
    pairs=[]
    for e in core:
        c=e['config']
        if c['model']!='xgb':continue
        partner=next(x for x in core if all(x['config'][k]==c[k] for k in ['dataset','protocol','seed']) and x['config']['model']=='lstm')
        pairs.append((e,partner,'xgb_minus_lstm'))
    window=[e for e in sources if e['config']['dataset']=='r5.2' and e['config']['model']=='lstm' and
            e['config']['protocol']=='S3' and e['kind'] in ['baseline','window_reference','window_repeat']]
    for seed in [11,22,33]:
        a=next(e for e in window if e['config']['seed']==seed and e['config']['window_days']==1)
        b=next(e for e in window if e['config']['seed']==seed and e['config']['window_days']==14)
        pairs.append((a,b,'window1_minus_window14'))
    assert len(pairs)==25
    for i,(ea,eb,contrast) in enumerate(pairs):
        c=ea['config'];state('paired_bootstrap',current=i+1,total=27,contrast=contrast,dataset=c['dataset'],protocol=c['protocol'],seed=c['seed'])
        a,ma=load(ea);b,mb=load(eb)
        rows+=paired(a,b,threshold(ma),threshold(mb),n_boot,20261018+i,
            dict(contrast=contrast,dataset=c['dataset'],protocol=c['protocol'],seed=c['seed'],run_a=ea['run_id'],run_b=eb['run_id']))
        save(rows,'paired_intervals.csv')
    state('cohort_diagnostics')
    details,scenarios,actors,matched=[],[],[],[]
    xgb=[e for e in core if e['config']['dataset']=='r5.2' and e['config']['model']=='xgb' and e['config']['protocol'] in ['S3','S4']]
    for e in xgb:
        p,m=load(e);c=e['config'];hit=p.y_score>=threshold(m)
        pos=p.loc[p.y_true==1];counts=pos.user.value_counts()
        meta=dict(dataset='r5.2',protocol=c['protocol'],seed=c['seed'],run_id=e['run_id'])
        temporal=pd.read_parquet(output(c)/'calibration_temporal_predictions.parquet')
        details.append(dict(**meta,n_test=len(p),positive_days=len(pos),positive_users=len(counts),
            known_malicious_users=m['n_test_insiders'],prevalence=float(p.y_true.mean()),pr_auc=m['pr_auc'],
            pr_auc_lift=m['pr_auc_lift'],precision=m['precision'],recall=m['recall'],f1=m['f1'],
            threshold=threshold(m),calibration_positive_days=int(temporal.y_true.sum()),calibration_n=len(temporal),
            train_days=m['audit']['train']['n'],train_positive_days=m['audit']['train']['n_pos'],
            fit_date_min=m['audit']['train']['date_min'],fit_date_max=m['audit']['train']['date_max'],
            top_actor_positive_share=float(counts.iloc[0]/len(pos)),top3_actor_positive_share=float(counts.iloc[:3].sum()/len(pos))))
        for scenario,g in p.loc[p.y_true==1].groupby('scenario_id'):
            scenarios.append(dict(**meta,scenario_id=scenario,positive_days=len(g),positive_share=len(g)/len(pos),
                users=g.user.nunique(),recall=float((g.y_score>=threshold(m)).mean())))
        for user,g in p.groupby('user'):
            if not g.y_true.sum():continue
            positives=g.y_true==1;detected=g.y_score>=threshold(m)
            actors.append(dict(**meta,user=user,positive_days=int(positives.sum()),negative_days=int((~positives).sum()),
                recall=float(detected[positives].mean()),false_positives=int(detected[~positives].sum()),
                within_user_ap=average_precision_score(g.y_true,g.y_score),
                score_positive_median=float(g.loc[positives,'y_score'].median())))
    for seed in [11,22]:
        e3=next(e for e in xgb if e['config']['protocol']=='S3' and e['config']['seed']==seed)
        e4=next(e for e in xgb if e['config']['protocol']=='S4' and e['config']['seed']==seed)
        p3,m3=load(e3);p4,m4=load(e4)
        assert set(p4.unit_id)<=set(p3.unit_id)
        subset=p3.set_index('unit_id').loc[p4.unit_id].reset_index()
        other=p3.loc[~p3.unit_id.isin(p4.unit_id)]
        ap3=average_precision_score(p3.y_true,p3.y_score);apsub=average_precision_score(subset.y_true,subset.y_score)
        ap4=average_precision_score(p4.y_true,p4.y_score)
        matched.append(dict(seed=seed,s3_full_ap=ap3,s3_on_s4_users_ap=apsub,s4_ap=ap4,
            cohort_subset_difference=apsub-ap3,model_difference_on_same_users=ap4-apsub,
            s3_other_users_ap=average_precision_score(other.y_true,other.y_score),
            s4_positive_days=int(p4.y_true.sum()),s4_positive_users=p4.loc[p4.y_true==1,'user'].nunique()))
        state('matched_cohort_bootstrap',seed=seed)
        rows+=paired(p4,subset,threshold(m4),threshold(m3),n_boot,20261118+seed,
            dict(contrast='s4_minus_s3_same_test_users',dataset='r5.2',protocol='S4_vs_S3_matched',seed=seed,run_a=e4['run_id'],run_b=e3['run_id']))
    save(rows,'paired_intervals.csv');save(details,'r52_xgb_cohorts.csv')
    save(scenarios,'r52_xgb_scenarios.csv');save(actors,'r52_xgb_actors.csv');save(matched,'r52_xgb_matched_cohorts.csv')
    state('dummy_baselines')
    dummy=[]
    for e in records.values():
        c=e['config'];m=read(output(c)/'metrics.json');n=m['n_test'];p=m['n_test_pos'];prevalence=p/n
        dummy.append(dict(run_id=e['run_id'],dataset=c['dataset'],model=c['model'],protocol=c['protocol'],seed=c['seed'],
            n_test=n,positive_days=p,prevalence=prevalence,benign_accuracy=1-prevalence,
            benign_precision=0.,benign_recall=0.,benign_f1=0.,constant_score_ap=prevalence,
            constant_score_roc_auc=.5 if 0<p<n else None,model_accuracy=m['accuracy'],
            accuracy_improvement_percentage_points=100*(m['accuracy']-(1-prevalence)),model_f1=m['f1'],model_ap=m['pr_auc']))
    save(dummy,'always_benign_baselines.csv')
    frame=pd.DataFrame(rows);cohort=pd.DataFrame(details);match=pd.DataFrame(matched);dummy=pd.DataFrame(dummy)
    write_report(frame,cohort,match,pd.DataFrame(scenarios),dummy,n_boot)
    plot(frame,match)
    assert hashes(records)==before,'A saved training artifact changed during analysis'
    write_json(DEST/'verification.json',dict(passed=True,original_runs_preserved=97,files_checked=len(before),
        weighted_metric_self_checks=tests,paired_comparisons=27,metrics_per_comparison=5,requested_bootstrap_resamples=n_boot,
        pair_alignment='unit_id, user, date and label exact equality asserted',models_retrained=0))
    state('complete',paired_comparisons=27,baselines=97,models_retrained=0)


def write_report(frame,cohort,match,scenarios,dummy,n_boot):
    ap=frame.loc[frame.metric=='pr_auc'];window=ap.loc[ap.contrast=='window1_minus_window14']
    text='# Final statistical and diagnostic analysis\n\n'
    text+='All analyses use frozen predictions and original validation-selected thresholds; no model was trained or selected again.\n\n'
    text+='## Paired user-cluster uncertainty\n\n'
    text+=(f'Each comparison resamples test users with replacement {n_boot} times, carrying all their user-days together. '
           'Both predictors receive exactly the same sampled user multiplicities. Predictions are aligned by unit ID and checked for identical users, dates and labels. '
           'Intervals are percentile 95% intervals for A minus B. Draws lacking either label class are excluded and valid counts are reported. '
           'The weighted AP implementation handles ties and was checked against sklearn on materialized repeated rows. '
           'Intervals condition on trained models, thresholds and test cohort. They do not measure training uncertainty, are not adjusted for multiple comparisons, '
           'and are exploratory rather than confirmatory significance tests. Do not pool repeated S3 seeds as independent test populations.\n\n')
    text+=table(ap,['contrast','dataset','protocol','seed','difference','ci_lo','ci_hi','valid_resamples','positive_users'])+'\n\n'
    tree=ap.loc[ap.contrast=='xgb_minus_lstm']
    text+=f'XGBoost has higher point AP in {int((tree.difference>0).sum())}/{len(tree)} matched model comparisons. '
    text+=f'The conditional AP interval lies entirely above zero in {int((tree.ci_lo>0).sum())}/{len(tree)} comparisons. '
    text+='These are descriptive counts across dependent comparisons, not a combined hypothesis test.\n\n'
    rare=ap.loc[ap.valid_resamples<.9*ap.requested_resamples]
    if not rare.empty:
        text+='**Rare-user warning:** Some cohorts lose more than 10% of resamples because no positive examples remain. '
        text+='Their reported intervals additionally condition on retaining both classes; they should not be treated as reliable confirmatory evidence.\n\n'
        text+=table(rare,['dataset','protocol','seed','positive_users','valid_resamples','requested_resamples'])+'\n\n'
    text+='### Sequence-length replication\n\n'
    text+=f'Window1 has higher AP in {int((window.difference>0).sum())}/3 seeds. Mean paired AP increase: {window.difference.mean():.4f}. '
    text+=f'The user-cluster AP interval excludes zero in {int(window.interval_excludes_zero.sum())}/3 seeds. '
    wf1=frame.loc[(frame.metric=='f1')&(frame.contrast=='window1_minus_window14')]
    text+=f'F1 also improves in {int((wf1.difference>0).sum())}/3 seeds; its interval excludes zero in {int(wf1.interval_excludes_zero.sum())}/3 seeds. '
    text+='Both configurations retain engineered G2 history. This supports a result about added sequence context under these settings, not an absence of temporal information.\n\n'
    text+='## Why does r5.2 XGBoost have higher mean AP on S4?\n\n'
    text+=('The original S3 mean (two model seeds, shared fixed test population) and S4 mean (three different held-out-user populations) '
           'are not estimates on the same test cohort. AP is sensitive to prevalence and score distributions. '
           'We therefore evaluate each available S3 XGBoost predictor on exactly the S4 test rows, for seeds11/22. '
           'S3 has training observations from these users; S4 has none. Their validation and fit populations also differ. '
           'This diagnostic separates a change in the evaluated cohort for a fixed S3 model from the remaining model difference, '
           'but cannot isolate a causal training effect. No S3 XGBoost seed33 exists, so no invented third pairing is included.\n\n')
    text+=table(match,list(match.columns))+'\n\n'
    for r in match.itertuples():
        text+=(f'- Seed {r.seed}: restricting the existing S3 predictor to S4 users changes AP from {r.s3_full_ap:.4f} '
               f'to {r.s3_on_s4_users_ap:.4f}; the S4 predictor scores {r.s4_ap:.4f} on those same rows.\n')
    if (match.cohort_subset_difference>0).all():
        text+='\nFor both available pairings, selecting the S4 cohort raises the same S3 predictor’s AP. This directly demonstrates a cohort-selection contribution to the raw protocol comparison. '
    if (match.model_difference_on_same_users<0).all():
        text+='On identical test rows, S4 scores below S3 for both available pairings. The higher overall S4 mean therefore does not demonstrate that holding users out improves the predictor. '
    matched_ci=ap.loc[ap.contrast=='s4_minus_s3_same_test_users']
    if ((matched_ci.ci_lo<=0)&(matched_ci.ci_hi>=0)).all():
        text+='The remaining same-cohort AP differences have intervals spanning zero in both seeds. There is no clear evidence here that the S4-trained predictor is better; cohort differences explain part of the raw gap, and the remainder is uncertain. '
    if cohort.loc[cohort.protocol=='S4','prevalence'].max()<cohort.loc[cohort.protocol=='S3','prevalence'].min():
        text+='S4 positive prevalence is lower than S3 in every seed, so a higher positive base rate does not explain its higher raw mean AP. '
    text+='\n### Cohort, calibration and attack composition\n\n'
    text+=table(cohort,['protocol','seed','positive_days','positive_users','prevalence','pr_auc','precision','recall','f1',
        'train_positive_days','calibration_positive_days','threshold','top3_actor_positive_share'])+'\n\n'
    text+=table(scenarios,['protocol','seed','scenario_id','positive_days','positive_share','users','recall'])+'\n\n'
    s4=scenarios.loc[(scenarios.protocol=='S4')&(scenarios.seed==11)&(scenarios.scenario_id==4)]
    s3=scenarios.loc[(scenarios.protocol=='S3')&(scenarios.seed==11)&(scenarios.scenario_id==4)]
    if len(s4)==1 and len(s3)==1:
        text+=f'For example, scenario 4 contributes {100*s4.positive_share.iloc[0]:.1f}% of positive days in S4 seed11, versus {100*s3.positive_share.iloc[0]:.1f}% in the full S3 test. '
    text+='S4 has five to seven positive users versus 34 in S3, making individual actors and scenario composition much more influential. '
    text+=('Scenario recall uses positive days only; it is not scenario-specific precision or AP. AP cannot be decomposed additively into scenario shares. '
           'Actor concentration and differing scenario mixtures provide context, not proof of which feature caused a prediction. '
           'Full per-actor performance is in r52_xgb_actors.csv; within-user AP uses only that user’s days and has a different negative population from overall AP.\n\n')
    text+='## Always-benign baseline\n\n'
    text+=(f'Across all 97 runs the always-benign accuracy ranges from {100*dummy.benign_accuracy.min():.3f}% '
           f'to {100*dummy.benign_accuracy.max():.3f}%, while malicious-day recall and F1 are zero. '
           'Undefined positive precision is reported as zero by convention. With a constant zero score, AP equals test prevalence; '
           'ROC-AUC is 0.5 when both classes are present. These are deterministic calculations, requiring no training. '
           'Accuracy improvements are provided in percentage points; emphasize AP, precision, recall, F1 and operational false alarms.\n\n')
    summary=dummy.groupby(['dataset','protocol']).agg(benign_accuracy_min=('benign_accuracy','min'),
        benign_accuracy_max=('benign_accuracy','max'),positive_days_min=('positive_days','min'),
        positive_days_max=('positive_days','max')).reset_index()
    text+=table(summary,list(summary.columns))+'\n\n'
    text+='## Paper use and limitations\n\n'
    text+=('The study now comprises 97 trained configurations: 50 original runs, 20 robustness runs, '
           '24 user-disjoint runs, and three sequence-length replications. '
           'S2/S4 results apply to XGBoost and LSTM only; other families were not evaluated in those settings. '
           'r4.2 S4 has only one to three known malicious test users; low positive-user counts and invalid bootstrap draw counts '
           'must accompany its scores. Unseen-user evaluation permits past unlabelled behavior for feature construction and is not zero-history cold start. '
           'Repeated seeds are not independent datasets; no causal leakage attribution, across-protocol significance claim, or conference acceptance claim follows.\n\n'
           'Reproduce with `myenv/Scripts/python.exe -m src.bootstrap -m src.paper_analysis --bootstrap 1000`. '
           'Implementation: src/paper_analysis.py. The original preprocessing, model code, trained models and saved metrics are unchanged. '
           'verification.json checks input hashes, alignment and scorer self-checks. See paired_intervals.csv for all five metrics '
           '(AP, precision, recall, F1, accuracy), always_benign_baselines.csv for every run, and figures/ for PNG/PDF plots.\n')
    (DEST/'FINAL_ANALYSIS.md').write_text(text,encoding='utf-8')


def plot(frame,match):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=DEST/'figures';folder.mkdir(exist_ok=True)
    sub=frame.loc[(frame.metric=='pr_auc')&(frame.protocol.isin(['S2','S4']))&(frame.contrast=='xgb_minus_lstm')].reset_index(drop=True)
    fig,ax=plt.subplots(figsize=(8,6))
    for i,r in sub.iterrows():
        ax.plot([r.ci_lo,r.ci_hi],[i,i],color='tab:blue');ax.plot(r.difference,i,'o',color='tab:blue')
    labels=[f'{r.dataset} {r.protocol} seed{r.seed}'+(' †' if r.dataset=='r4.2' and r.protocol=='S4' else '')
            for r in sub.itertuples()]
    ax.set_yticks(range(len(sub)),labels)
    ax.axvline(0,color='gray',ls='--');ax.set_xlabel('AP difference: XGBoost − LSTM (paired user 95% interval)')
    fig.text(.5,.01,'† Sparse malicious users; intervals condition on resamples retaining both classes.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.04,1,1))
    for ext in ['png','pdf']:fig.savefig(folder/f'paired_user_disjoint_ap.{ext}',dpi=200)
    plt.close(fig)
    window=frame.loc[(frame.metric=='pr_auc')&(frame.contrast=='window1_minus_window14')]
    fig,ax=plt.subplots(figsize=(6,3))
    for i,r in enumerate(window.itertuples()):
        ax.plot([r.ci_lo,r.ci_hi],[i,i],color='tab:green');ax.plot(r.difference,i,'o',color='tab:green')
    ax.set_yticks(range(len(window)),[f'Seed {s}' for s in window.seed]);ax.axvline(0,color='gray',ls='--')
    ax.set_xlabel('AP difference: window 1 − window 14 (paired user 95% interval)');fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(folder/f'window_paired_intervals.{ext}',dpi=200)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,4))
    for r in match.itertuples():
        ax.plot(range(3),[r.s3_full_ap,r.s3_on_s4_users_ap,r.s4_ap],marker='o',label=f'Seed {r.seed}')
    ax.set_xticks(range(3),['S3 full test','S3 on S4 users','S4 same test users']);ax.set_ylabel('Average precision')
    ax.set_title('r5.2 XGBoost: cohort and predictor comparison');ax.legend();fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(folder/f'r52_xgb_matched_cohort.{ext}',dpi=200)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--bootstrap',type=int,default=1000)
    parser.add_argument('--refresh-report',action='store_true');args=parser.parse_args()
    try:
        if args.refresh_report:
            frame=pd.read_csv(DEST/'paired_intervals.csv')
            cohort=pd.read_csv(DEST/'r52_xgb_cohorts.csv');match=pd.read_csv(DEST/'r52_xgb_matched_cohorts.csv')
            dummy=pd.read_csv(DEST/'always_benign_baselines.csv')
            records=registry()
            for r in dummy.itertuples():
                labels=pd.read_parquet(output(records[r.run_id]['config'])/'predictions.parquet',columns=['y_true']).y_true
                assert len(labels)==r.n_test and int(labels.sum())==r.positive_days
                assert np.isclose(float((labels==0).mean()),r.benign_accuracy,atol=1e-12)
            write_report(frame,cohort,match,pd.read_csv(DEST/'r52_xgb_scenarios.csv'),dummy,args.bootstrap)
            plot(frame,match)
            assert hashes(records)==read(DEST/'input_hashes.json')
            verification=read(DEST/'verification.json');verification['dummy_baselines_independently_checked']=len(dummy)
            write_json(DEST/'verification.json',verification)
            state('complete',paired_comparisons=27,baselines=97,models_retrained=0)
        else:
            run(args.bootstrap)
    except Exception as exc:
        DEST.mkdir(parents=True,exist_ok=True);state('failed',error=str(exc));raise
