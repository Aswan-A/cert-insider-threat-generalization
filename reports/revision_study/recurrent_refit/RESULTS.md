# Full-window recurrent refits (fixed preselected epochs)

The baseline recurrent runs are fitted on rows that exclude the validation and both calibration
sets, so S1 fitting stops where the temporal calibration begins and S3 fitting ends on
24 November 2010 although its test starts on 6 February 2011. Here LSTM and GRU are refitted
on the complete outer training partition (splits/revision_refit, as for the XGBoost/RF refits)
with the baseline settings. Validation rows are then inside the fitting data, so early stopping
is replaced by a preselected epoch count: the epoch at which the corresponding baseline run
reached its best validation AP. The final weights are used; no refit-time selection.

Contrasts (paired user-cluster intervals, 1,000 resamples): refit minus baseline on the
baseline test rows, and the refitted S1 minus S3 models on the matched rows (S1 test rows
inside the S3 test period). Only threshold-free ranking metrics are interpreted.


## Runs

| dataset | model | protocol | seed | epochs | refit_ap | refit_roc_auc | baseline_ap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| r4.2 | lstm | S1 | 11 | 8 | 0.9119 | 0.9991 | 0.8894 |
| r4.2 | lstm | S1 | 22 | 7 | 0.9324 | 0.9996 | 0.9339 |
| r4.2 | lstm | S1 | 33 | 8 | 0.8998 | 0.9985 | 0.9147 |
| r4.2 | lstm | S3 | 11 | 5 | 0.5871 | 0.9802 | 0.6479 |
| r4.2 | lstm | S3 | 22 | 4 | 0.6574 | 0.9736 | 0.6702 |
| r4.2 | gru | S1 | 11 | 7 | 0.8988 | 0.9993 | 0.8911 |
| r4.2 | gru | S1 | 22 | 8 | 0.9506 | 0.9998 | 0.9084 |
| r4.2 | gru | S1 | 33 | 8 | 0.9422 | 0.9995 | 0.9123 |
| r4.2 | gru | S3 | 11 | 4 | 0.7628 | 0.9961 | 0.5311 |
| r4.2 | gru | S3 | 22 | 7 | 0.7659 | 0.9978 | 0.6615 |
| r5.2 | lstm | S1 | 11 | 8 | 0.9143 | 0.9990 | 0.8306 |
| r5.2 | lstm | S1 | 22 | 8 | 0.8941 | 0.9995 | 0.8680 |
| r5.2 | lstm | S1 | 33 | 7 | 0.9289 | 0.9998 | 0.8689 |
| r5.2 | lstm | S3 | 11 | 8 | 0.7270 | 0.9638 | 0.5891 |
| r5.2 | lstm | S3 | 22 | 6 | 0.7478 | 0.9710 | 0.6269 |
| r5.2 | gru | S1 | 11 | 8 | 0.9133 | 0.9984 | 0.8774 |
| r5.2 | gru | S1 | 22 | 8 | 0.9069 | 0.9997 | 0.8826 |
| r5.2 | gru | S1 | 33 | 6 | 0.9194 | 0.9997 | 0.9046 |
| r5.2 | gru | S3 | 11 | 8 | 0.7428 | 0.9834 | 0.6201 |
| r5.2 | gru | S3 | 22 | 6 | 0.7092 | 0.9838 | 0.6641 |

## Matched S1 vs S3 (refits)

| dataset | model | seed | s1_on_matched_ap | s3_on_matched_ap | matched_difference | matched_rows | matched_positive_days | matched_positive_users |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r4.2 | lstm | 11 | 0.9203 | 0.7330 | 0.1873 | 20213 | 27 | 9 |
| r4.2 | lstm | 22 | 0.9188 | 0.6455 | 0.2733 | 20240 | 27 | 10 |
| r4.2 | gru | 11 | 0.9285 | 0.8301 | 0.0984 | 20213 | 27 | 9 |
| r4.2 | gru | 22 | 1.0000 | 0.7016 | 0.2984 | 20240 | 27 | 10 |
| r5.2 | lstm | 11 | 0.9673 | 0.6158 | 0.3516 | 41924 | 60 | 19 |
| r5.2 | lstm | 22 | 0.9391 | 0.7217 | 0.2174 | 41492 | 47 | 19 |
| r5.2 | gru | 11 | 0.9046 | 0.6226 | 0.2820 | 41924 | 60 | 19 |
| r5.2 | gru | 22 | 0.9561 | 0.6810 | 0.2751 | 41492 | 47 | 19 |

## Paired AP intervals

| contrast | dataset | model | protocol | seed | value_a | value_b | difference | ci_lo | ci_hi | valid_resamples | positive_users | positive_days |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| refit_minus_baseline | r4.2 | lstm | S1 | 11 | 0.9119 | 0.8894 | 0.0225 | -0.0037 | 0.0502 | 1000 | 52 | 197 |
| refit_minus_baseline | r4.2 | lstm | S1 | 22 | 0.9324 | 0.9339 | -0.0014 | -0.0244 | 0.0228 | 1000 | 47 | 197 |
| refit_minus_baseline | r4.2 | lstm | S1 | 33 | 0.8998 | 0.9147 | -0.0149 | -0.0542 | 0.0252 | 1000 | 47 | 197 |
| refit_minus_baseline | r4.2 | lstm | S3 | 11 | 0.5871 | 0.6479 | -0.0608 | -0.2610 | 0.1988 | 1000 | 14 | 156 |
| refit_minus_baseline | r4.2 | lstm | S3 | 22 | 0.6574 | 0.6702 | -0.0128 | -0.0720 | 0.1030 | 1000 | 14 | 156 |
| refit_s1_minus_s3_matched | r4.2 | lstm | S1_vs_S3_matched | 11 | 0.9203 | 0.7330 | 0.1873 | -0.0470 | 0.4907 | 1000 | 9 | 27 |
| refit_s1_minus_s3_matched | r4.2 | lstm | S1_vs_S3_matched | 22 | 0.9188 | 0.6455 | 0.2733 | 0.0265 | 0.5625 | 1000 | 10 | 27 |
| refit_minus_baseline | r4.2 | gru | S1 | 11 | 0.8988 | 0.8911 | 0.0077 | -0.0235 | 0.0476 | 1000 | 52 | 197 |
| refit_minus_baseline | r4.2 | gru | S1 | 22 | 0.9506 | 0.9084 | 0.0422 | 0.0004 | 0.0863 | 1000 | 47 | 197 |
| refit_minus_baseline | r4.2 | gru | S1 | 33 | 0.9422 | 0.9123 | 0.0299 | 0.0073 | 0.0569 | 1000 | 47 | 197 |
| refit_minus_baseline | r4.2 | gru | S3 | 11 | 0.7628 | 0.5311 | 0.2317 | 0.0968 | 0.3677 | 1000 | 14 | 156 |
| refit_minus_baseline | r4.2 | gru | S3 | 22 | 0.7659 | 0.6615 | 0.1044 | -0.0347 | 0.2791 | 1000 | 14 | 156 |
| refit_s1_minus_s3_matched | r4.2 | gru | S1_vs_S3_matched | 11 | 0.9285 | 0.8301 | 0.0984 | -0.0544 | 0.3164 | 1000 | 9 | 27 |
| refit_s1_minus_s3_matched | r4.2 | gru | S1_vs_S3_matched | 22 | 1.0000 | 0.7016 | 0.2984 | 0.1054 | 0.5249 | 1000 | 10 | 27 |
| refit_minus_baseline | r5.2 | lstm | S1 | 11 | 0.9143 | 0.8306 | 0.0837 | 0.0141 | 0.1759 | 1000 | 70 | 261 |
| refit_minus_baseline | r5.2 | lstm | S1 | 22 | 0.8941 | 0.8680 | 0.0261 | -0.0111 | 0.0598 | 1000 | 71 | 261 |
| refit_minus_baseline | r5.2 | lstm | S1 | 33 | 0.9289 | 0.8689 | 0.0600 | 0.0218 | 0.1029 | 1000 | 72 | 261 |
| refit_minus_baseline | r5.2 | lstm | S3 | 11 | 0.7270 | 0.5891 | 0.1379 | 0.0588 | 0.2196 | 1000 | 34 | 272 |
| refit_minus_baseline | r5.2 | lstm | S3 | 22 | 0.7478 | 0.6269 | 0.1209 | 0.0361 | 0.2190 | 1000 | 34 | 272 |
| refit_s1_minus_s3_matched | r5.2 | lstm | S1_vs_S3_matched | 11 | 0.9673 | 0.6158 | 0.3516 | 0.0296 | 0.5799 | 1000 | 19 | 60 |
| refit_s1_minus_s3_matched | r5.2 | lstm | S1_vs_S3_matched | 22 | 0.9391 | 0.7217 | 0.2174 | 0.0371 | 0.4170 | 1000 | 19 | 47 |
| refit_minus_baseline | r5.2 | gru | S1 | 11 | 0.9133 | 0.8774 | 0.0360 | -0.0012 | 0.0848 | 1000 | 70 | 261 |
| refit_minus_baseline | r5.2 | gru | S1 | 22 | 0.9069 | 0.8826 | 0.0243 | -0.0071 | 0.0561 | 1000 | 71 | 261 |
| refit_minus_baseline | r5.2 | gru | S1 | 33 | 0.9194 | 0.9046 | 0.0148 | -0.0229 | 0.0583 | 1000 | 72 | 261 |
| refit_minus_baseline | r5.2 | gru | S3 | 11 | 0.7428 | 0.6201 | 0.1228 | 0.0272 | 0.2379 | 1000 | 34 | 272 |
| refit_minus_baseline | r5.2 | gru | S3 | 22 | 0.7092 | 0.6641 | 0.0451 | -0.0318 | 0.1410 | 1000 | 34 | 272 |
| refit_s1_minus_s3_matched | r5.2 | gru | S1_vs_S3_matched | 11 | 0.9046 | 0.6226 | 0.2820 | 0.0457 | 0.4760 | 1000 | 19 | 60 |
| refit_s1_minus_s3_matched | r5.2 | gru | S1_vs_S3_matched | 22 | 0.9561 | 0.6810 | 0.2751 | 0.0637 | 0.4538 | 1000 | 19 | 47 |
