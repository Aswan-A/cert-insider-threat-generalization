# One-day robustness follow-up

20/20 runs completed and independently verified. Original 50 runs are preserved.

Two releases; seed 11; natural imbalance; frozen 220-feature schema except the explicit G2 ablation; same shared training, scaling, validation and evaluation code. S1 uses random calibration T1; S3 uses temporal calibration T2. All thresholds and early stopping use validation labels. Oracle thresholds are diagnostic only.

Cutoffs 60% and 70% use the same seven-day embargo and calibration reservation algorithm as the 80% baseline. They change both training coverage and test populations; differences are not causal estimates of time alone. Window 1 retains engineered G2 history; removing G2 is a separate XGBoost experiment. The 20-epoch/patience-5 check continues copied baseline optimizer, model and RNG checkpoints; its reported training time covers additional computation only.

| dataset | model | protocol | kind | pr_auc | precision | recall | f1 | accuracy | delta_pr_auc | delta_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r4.2 | xgb | S1 | no_G2 | 0.9281 | 0.9760 | 0.8274 | 0.8956 | 0.9996 | -0.0424 | -0.0283 |
| r4.2 | xgb | S3 | no_G2 | 0.8277 | 0.8367 | 0.7885 | 0.8119 | 0.9994 | -0.1356 | -0.1020 |
| r5.2 | xgb | S1 | no_G2 | 0.8503 | 0.9429 | 0.7586 | 0.8408 | 0.9996 | -0.0681 | -0.0217 |
| r5.2 | xgb | S3 | no_G2 | 0.7102 | 0.8522 | 0.6360 | 0.7284 | 0.9994 | -0.1515 | -0.0699 |
| r4.2 | lstm | S1 | window1 | 0.8025 | 0.8431 | 0.6548 | 0.7371 | 0.9991 | -0.0869 | -0.0901 |
| r4.2 | lstm | S3 | window1 | 0.6017 | 0.6218 | 0.4744 | 0.5382 | 0.9987 | -0.0463 | -0.0812 |
| r5.2 | lstm | S1 | window1 | 0.7801 | 0.7609 | 0.6705 | 0.7128 | 0.9993 | -0.0505 | -0.0724 |
| r5.2 | lstm | S3 | window1 | 0.7281 | 0.7864 | 0.6360 | 0.7033 | 0.9993 | 0.1390 | 0.1008 |
| r4.2 | lstm | S3 | cutoff60 | 0.4059 | 0.6288 | 0.3470 | 0.4472 | 0.9982 | -0.2421 | -0.1722 |
| r4.2 | lstm | S3 | cutoff70 | 0.5301 | 0.5326 | 0.5485 | 0.5404 | 0.9983 | -0.1179 | -0.0790 |
| r4.2 | xgb | S3 | cutoff60 | 0.8506 | 0.6401 | 0.8530 | 0.7314 | 0.9987 | -0.1126 | -0.1825 |
| r4.2 | xgb | S3 | cutoff70 | 0.9354 | 0.8322 | 0.9067 | 0.8679 | 0.9995 | -0.0279 | -0.0461 |
| r5.2 | lstm | S3 | cutoff60 | 0.3857 | 0.5036 | 0.4172 | 0.4563 | 0.9984 | -0.2034 | -0.1461 |
| r5.2 | lstm | S3 | cutoff70 | 0.2940 | 0.5026 | 0.2141 | 0.3003 | 0.9986 | -0.2950 | -0.3021 |
| r5.2 | xgb | S3 | cutoff60 | 0.8304 | 0.7962 | 0.7651 | 0.7803 | 0.9993 | -0.0312 | -0.0179 |
| r5.2 | xgb | S3 | cutoff70 | 0.8278 | 0.8994 | 0.6909 | 0.7815 | 0.9994 | -0.0339 | -0.0168 |
| r4.2 | gru | S3 | convergence20 | 0.5311 | 0.6410 | 0.4808 | 0.5495 | 0.9988 | 0.0000 | 0.0000 |
| r4.2 | lstm | S3 | convergence20 | 0.6479 | 0.7411 | 0.5321 | 0.6194 | 0.9990 | 0.0000 | 0.0000 |
| r5.2 | gru | S3 | convergence20 | 0.6241 | 0.8491 | 0.4963 | 0.6265 | 0.9992 | 0.0040 | -0.0155 |
| r5.2 | lstm | S3 | convergence20 | 0.5512 | 0.7952 | 0.4853 | 0.6027 | 0.9992 | -0.0379 | 0.0003 |

## Observations

- r4.2 xgb S1 no_G2: AP 0.9281 (-0.0424 vs seed-11 baseline); F1 0.8956 (-0.0283).
- r4.2 xgb S3 no_G2: AP 0.8277 (-0.1356 vs seed-11 baseline); F1 0.8119 (-0.1020).
- r5.2 xgb S1 no_G2: AP 0.8503 (-0.0681 vs seed-11 baseline); F1 0.8408 (-0.0217).
- r5.2 xgb S3 no_G2: AP 0.7102 (-0.1515 vs seed-11 baseline); F1 0.7284 (-0.0699).
- r4.2 lstm S1 window1: AP 0.8025 (-0.0869 vs seed-11 baseline); F1 0.7371 (-0.0901).
- r4.2 lstm S3 window1: AP 0.6017 (-0.0463 vs seed-11 baseline); F1 0.5382 (-0.0812).
- r5.2 lstm S1 window1: AP 0.7801 (-0.0505 vs seed-11 baseline); F1 0.7128 (-0.0724).
- r5.2 lstm S3 window1: AP 0.7281 (+0.1390 vs seed-11 baseline); F1 0.7033 (+0.1008).
- r4.2 lstm S3 cutoff60: AP 0.4059 (-0.2421 vs seed-11 baseline); F1 0.4472 (-0.1722).
- r4.2 lstm S3 cutoff70: AP 0.5301 (-0.1179 vs seed-11 baseline); F1 0.5404 (-0.0790).
- r4.2 xgb S3 cutoff60: AP 0.8506 (-0.1126 vs seed-11 baseline); F1 0.7314 (-0.1825).
- r4.2 xgb S3 cutoff70: AP 0.9354 (-0.0279 vs seed-11 baseline); F1 0.8679 (-0.0461).
- r5.2 lstm S3 cutoff60: AP 0.3857 (-0.2034 vs seed-11 baseline); F1 0.4563 (-0.1461).
- r5.2 lstm S3 cutoff70: AP 0.2940 (-0.2950 vs seed-11 baseline); F1 0.3003 (-0.3021).
- r5.2 xgb S3 cutoff60: AP 0.8304 (-0.0312 vs seed-11 baseline); F1 0.7803 (-0.0179).
- r5.2 xgb S3 cutoff70: AP 0.8278 (-0.0339 vs seed-11 baseline); F1 0.7815 (-0.0168).
- r4.2 gru S3 convergence20: AP 0.5311 (+0.0000 vs seed-11 baseline); F1 0.5495 (+0.0000).
- r4.2 lstm S3 convergence20: AP 0.6479 (+0.0000 vs seed-11 baseline); F1 0.6194 (+0.0000).
- r5.2 gru S3 convergence20: AP 0.6241 (+0.0040 vs seed-11 baseline); F1 0.6265 (-0.0155).
- r5.2 lstm S3 convergence20: AP 0.5512 (-0.0379 vs seed-11 baseline); F1 0.6027 (+0.0003).

## Interpretation and limitations

These are exploratory single-seed sensitivity checks motivated by previously viewed results. They do not establish statistical significance, model-family superiority, or acceptance at a venue. User-cluster intervals condition on each trained model and selected threshold; they do not capture training-seed uncertainty. Monthly and scenario subgroup results require their positive counts alongside scores. Accuracy is dominated by benign days; emphasize AP, precision, recall and F1. Convergence improvements support an optimization-budget explanation; unchanged results do not prove intrinsic architecture failure. History ablations test specific available information, not whether users have temporal behavior in general.

## Files and reproduction

`src/oneday_robustness.py` orchestrates cloned configs and isolated cutoffs; `src/run_one.py`, `src/shared.py`, `Code/Common/common.py`, and existing `src/models/` modules execute unchanged. `manifest.json` contains every resolved config and baseline pairing; `design.json` freezes the scope; `split_audit.json` records population counts; `verification.json` recomputes metrics from saved predictions. Per-run models, checkpoints, fitted preprocessors and predictions are under `results/oneday_robustness/`. Use the original `reports/RESEARCH_BRIEF_r4.2_r5.2.md` for the complete baseline methodology and results.
