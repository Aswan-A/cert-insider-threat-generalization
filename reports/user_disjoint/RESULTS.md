# User-disjoint evaluation and sequence-length replication

27/27 new runs completed and verified. Original 70 runs are preserved.

S1 random user-days and S3 chronological/shared-user results are reused. S2 holds users out over the full timeline; S4 holds users out and tests strictly after the 80% date cutoff, with a seven-day embargo. Both releases use XGBoost and LSTM, seeds 11/22/33, natural imbalance and the frozen 220 inputs. Training code, scaling, architecture, optimization and eight-epoch/patience-three budget match the baseline. Each user-disjoint seed changes both users and model randomness. S1 has three baseline seeds; S3 has two.

Fit, validation and test users are disjoint. Both threshold calibrations use only held-out validation users. S4 validation additionally follows fit dates with the embargo. T1 is random calibration for S1/S2; T2 is temporal calibration for S3/S4. Thresholds never use test labels except the explicitly named oracle diagnostic. All fitted transformations see fit rows only. Past unlabelled behavior of unseen users is available for features/windows; this is not zero-history cold start. User partitions stratify known insiders using the existing label-informed evaluation algorithm.

## Protocol results

| dataset | model | protocol | n_seeds | pr_auc_mean | pr_auc_std | precision_mean | recall_mean | f1_mean | accuracy_mean | min_malicious_users | underpowered_runs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r4.2 | lstm | S1 | 3 | 0.9127 | 0.0223 | 0.8797 | 0.8460 | 0.8619 | 0.9995 | 45 | 0 |
| r4.2 | lstm | S2 | 3 | 0.4705 | 0.0822 | 0.3970 | 0.5528 | 0.4460 | 0.9972 | 14 | 0 |
| r4.2 | lstm | S3 | 2 | 0.6591 | 0.0158 | 0.7213 | 0.5673 | 0.6338 | 0.9990 | 13 | 0 |
| r4.2 | lstm | S4 | 3 | 0.6054 | 0.1419 | 0.5404 | 0.6173 | 0.5441 | 0.9982 | 1 | 2 |
| r4.2 | xgb | S1 | 3 | 0.9707 | 0.0014 | 0.9482 | 0.9255 | 0.9365 | 0.9998 | 45 | 0 |
| r4.2 | xgb | S2 | 3 | 0.8529 | 0.0875 | 0.8270 | 0.7558 | 0.7815 | 0.9991 | 14 | 0 |
| r4.2 | xgb | S3 | 2 | 0.9676 | 0.0061 | 0.9393 | 0.8910 | 0.9145 | 0.9997 | 13 | 0 |
| r4.2 | xgb | S4 | 3 | 0.9471 | 0.0125 | 0.9444 | 0.7000 | 0.7449 | 0.9995 | 1 | 2 |
| r5.2 | lstm | S1 | 3 | 0.8558 | 0.0218 | 0.8511 | 0.7586 | 0.8021 | 0.9995 | 70 | 0 |
| r5.2 | lstm | S2 | 3 | 0.4054 | 0.2217 | 0.4567 | 0.5251 | 0.4124 | 0.9974 | 20 | 0 |
| r5.2 | lstm | S3 | 2 | 0.6080 | 0.0267 | 0.8127 | 0.5074 | 0.6204 | 0.9992 | 34 | 0 |
| r5.2 | lstm | S4 | 3 | 0.3440 | 0.1268 | 0.3882 | 0.6173 | 0.4605 | 0.9983 | 5 | 0 |
| r5.2 | xgb | S1 | 3 | 0.9436 | 0.0223 | 0.9350 | 0.8404 | 0.8847 | 0.9997 | 70 | 0 |
| r5.2 | xgb | S2 | 3 | 0.8620 | 0.0834 | 0.7536 | 0.7850 | 0.7299 | 0.9992 | 20 | 0 |
| r5.2 | xgb | S3 | 2 | 0.8583 | 0.0047 | 0.9610 | 0.6783 | 0.7952 | 0.9995 | 34 | 0 |
| r5.2 | xgb | S4 | 3 | 0.9051 | 0.0716 | 0.8772 | 0.7708 | 0.8131 | 0.9996 | 5 | 0 |

## Sequence-length replication

| seed | window_days | pr_auc | precision | recall | f1 | accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| 22 | 1 | 0.6688 | 0.6746 | 0.6250 | 0.6489 | 0.9991 |
| 33 | 1 | 0.7057 | 0.7020 | 0.6581 | 0.6793 | 0.9992 |
| 33 | 14 | 0.4896 | 0.6489 | 0.4485 | 0.5304 | 0.9990 |
| 11 | 1 | 0.7281 | 0.7864 | 0.6360 | 0.7033 | 0.9993 |
| 11 | 14 | 0.5891 | 0.8741 | 0.4596 | 0.6024 | 0.9992 |
| 22 | 14 | 0.6269 | 0.7512 | 0.5551 | 0.6385 | 0.9992 |

The window experiment fixes S3 membership to split seed 11 and changes only window length within each model seed. Previously completed seed11 window1 and seed11/22 window14 are reused; seed22 window1 and seed33 windows1/14 are new. Window1 still contains G2 engineered history. Three model seeds assess consistency, not independent test populations.

## Interpretation limits

Scores across protocols change training size and test populations; differences are descriptive, not isolated causal estimates of leakage. Preselected seeds are retained even if low powered. Inspect split_audit.json and per-run positive counts. Seed standard deviations are not confidence intervals. User-cluster intervals condition on the fitted model and chosen threshold; rare malicious users can make those intervals unstable. These follow-up experiments were motivated by earlier observed test results.

## Reproduction and outputs

Entry point: `myenv/Scripts/python.exe -m src.bootstrap -m src.user_disjoint_study`. `src/user_disjoint_study.py` creates isolated partitions using unchanged `src/make_splits.py` and `Code/Common/common.py`; `src/run_one.py`, `src/shared.py`, `src/models/xgb.py`, `src/models/lstm.py` and `src/models/recurrent.py` train/evaluate unchanged. Runtime schema routing uses `src/sequential_r52.py`; each model family retains its separate Python module. `manifest.json` contains configs plus reused references, `design.json` freezes scope, `split_audit.json` records partition power/separation, and `verification.json` recomputes completed scores from predictions. Per-run models, checkpoints, preprocessors and predictions are saved under `results/user_disjoint/`. Final reports include policy metrics, cluster intervals, scenarios, monthly metrics, actor detections and figures.
