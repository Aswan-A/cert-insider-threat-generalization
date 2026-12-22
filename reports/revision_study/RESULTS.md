# Revision study: identity proxies, conventional refits, recurrent budgets and matched protocols

52 new runs verified from saved predictions; the 97 earlier runs are unchanged. Paired intervals resample test users 1000 times with identical multiplicities for both predictors. They condition on fitted models and thresholds, are unadjusted for multiplicity and are exploratory.

## New runs

| dataset | model | protocol | seed | kind | pr_auc | baseline_pr_auc | delta_pr_auc | f1 | delta_f1 | roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r4.2 | xgb | S1 | 11 | no_G3 | 0.9674 | 0.9705 | -0.0031 | 0.9152 | -0.0087 | 0.9999 |
| r4.2 | xgb | S1 | 22 | no_G3 | 0.9683 | 0.9695 | -0.0011 | 0.9323 | 0.0061 | 0.9998 |
| r4.2 | xgb | S1 | 33 | no_G3 | 0.9686 | 0.9723 | -0.0037 | 0.9337 | -0.0257 | 0.9998 |
| r4.2 | xgb | S3 | 11 | no_G3 | 0.9698 | 0.9632 | 0.0066 | 0.9191 | 0.0052 | 0.9999 |
| r4.2 | xgb | S3 | 22 | no_G3 | 0.9751 | 0.9719 | 0.0031 | 0.9164 | 0.0014 | 0.9999 |
| r4.2 | xgb | S2 | 11 | no_G3 | 0.7533 | 0.7674 | -0.0140 | 0.5982 | -0.0596 | 0.9862 |
| r4.2 | xgb | S2 | 22 | no_G3 | 0.9346 | 0.9422 | -0.0076 | 0.8741 | -0.0042 | 0.9998 |
| r4.2 | xgb | S2 | 33 | no_G3 | 0.8635 | 0.8492 | 0.0143 | 0.8455 | 0.0370 | 0.9740 |
| r4.2 | lstm | S1 | 11 | no_G3 | 0.8905 | 0.8894 | 0.0011 | 0.8361 | 0.0088 | 0.9992 |
| r4.2 | lstm | S3 | 11 | no_G3 | 0.5991 | 0.6479 | -0.0489 | 0.5447 | -0.0747 | 0.9920 |
| r5.2 | xgb | S1 | 11 | no_G3 | 0.9179 | 0.9184 | -0.0005 | 0.8511 | -0.0114 | 0.9995 |
| r5.2 | xgb | S1 | 22 | no_G3 | 0.9580 | 0.9606 | -0.0026 | 0.8880 | -0.0070 | 0.9999 |
| r5.2 | xgb | S1 | 33 | no_G3 | 0.9479 | 0.9519 | -0.0040 | 0.8920 | -0.0044 | 0.9998 |
| r5.2 | xgb | S3 | 11 | no_G3 | 0.8769 | 0.8617 | 0.0152 | 0.8167 | 0.0184 | 0.9977 |
| r5.2 | xgb | S3 | 22 | no_G3 | 0.8733 | 0.8550 | 0.0183 | 0.8330 | 0.0408 | 0.9977 |
| r5.2 | xgb | S2 | 11 | no_G3 | 0.9595 | 0.9572 | 0.0023 | 0.8922 | 0.0512 | 0.9999 |
| r5.2 | xgb | S2 | 22 | no_G3 | 0.8558 | 0.8015 | 0.0543 | 0.4699 | -0.0874 | 0.9996 |
| r5.2 | xgb | S2 | 33 | no_G3 | 0.8684 | 0.8272 | 0.0411 | 0.8307 | 0.0393 | 0.9970 |
| r5.2 | lstm | S1 | 11 | no_G3 | 0.8327 | 0.8306 | 0.0021 | 0.7857 | 0.0004 | 0.9957 |
| r5.2 | lstm | S3 | 11 | no_G3 | 0.5106 | 0.5891 | -0.0785 | 0.5542 | -0.0482 | 0.9707 |
| r4.2 | xgb | S1 | 11 | refit | 0.9799 | 0.9705 | 0.0094 | NA | NA | 0.9999 |
| r4.2 | xgb | S1 | 22 | refit | 0.9730 | 0.9695 | 0.0035 | NA | NA | 0.9999 |
| r4.2 | xgb | S1 | 33 | refit | 0.9795 | 0.9723 | 0.0072 | NA | NA | 0.9999 |
| r4.2 | xgb | S3 | 11 | refit | 0.9650 | 0.9632 | 0.0018 | NA | NA | 0.9998 |
| r4.2 | xgb | S3 | 22 | refit | 0.9739 | 0.9719 | 0.0019 | NA | NA | 0.9999 |
| r5.2 | xgb | S1 | 11 | refit | 0.9486 | 0.9184 | 0.0302 | NA | NA | 0.9994 |
| r5.2 | xgb | S1 | 22 | refit | 0.9674 | 0.9606 | 0.0068 | NA | NA | 0.9999 |
| r5.2 | xgb | S1 | 33 | refit | 0.9626 | 0.9519 | 0.0107 | NA | NA | 0.9999 |
| r5.2 | xgb | S3 | 11 | refit | 0.8920 | 0.8617 | 0.0303 | NA | NA | 0.9994 |
| r5.2 | xgb | S3 | 22 | refit | 0.8983 | 0.8550 | 0.0433 | NA | NA | 0.9995 |
| r4.2 | rf | S1 | 11 | refit | 0.9621 | 0.9484 | 0.0137 | NA | NA | 0.9998 |
| r4.2 | rf | S1 | 22 | refit | 0.9612 | 0.9537 | 0.0075 | NA | NA | 0.9998 |
| r4.2 | rf | S1 | 33 | refit | 0.9633 | 0.9596 | 0.0037 | NA | NA | 0.9999 |
| r4.2 | rf | S3 | 11 | refit | 0.9553 | 0.8916 | 0.0638 | NA | NA | 0.9999 |
| r4.2 | rf | S3 | 22 | refit | 0.9621 | 0.9067 | 0.0554 | NA | NA | 0.9999 |
| r5.2 | rf | S1 | 11 | refit | 0.9314 | 0.9056 | 0.0258 | NA | NA | 0.9996 |
| r5.2 | rf | S1 | 22 | refit | 0.9408 | 0.9269 | 0.0139 | NA | NA | 0.9999 |
| r5.2 | rf | S1 | 33 | refit | 0.9513 | 0.9349 | 0.0164 | NA | NA | 0.9999 |
| r5.2 | rf | S3 | 11 | refit | 0.8743 | 0.8676 | 0.0067 | NA | NA | 0.9968 |
| r5.2 | rf | S3 | 22 | refit | 0.8667 | 0.8690 | -0.0022 | NA | NA | 0.9965 |
| r4.2 | lstm | S1 | 11 | class_weight | 0.8620 | 0.8894 | -0.0273 | 0.7668 | -0.0604 | 0.9995 |
| r4.2 | lstm | S3 | 11 | class_weight | 0.3835 | 0.6479 | -0.2644 | 0.4491 | -0.1703 | 0.9968 |
| r4.2 | lstm | S3 | 22 | class_weight | 0.4080 | 0.6702 | -0.2622 | 0.4828 | -0.1655 | 0.9832 |
| r5.2 | lstm | S1 | 11 | class_weight | 0.8437 | 0.8306 | 0.0131 | 0.7500 | -0.0353 | 0.9954 |
| r5.2 | lstm | S3 | 11 | class_weight | 0.5272 | 0.5891 | -0.0618 | 0.5602 | -0.0423 | 0.9047 |
| r5.2 | lstm | S3 | 22 | class_weight | 0.3786 | 0.6269 | -0.2483 | 0.4706 | -0.1679 | 0.9634 |
| r4.2 | lstm | S1 | 11 | tuned | 0.9307 | 0.8894 | 0.0414 | 0.8842 | 0.0570 | 0.9995 |
| r4.2 | lstm | S3 | 11 | tuned | 0.5521 | 0.6479 | -0.0958 | 0.4978 | -0.1216 | 0.9831 |
| r4.2 | lstm | S3 | 22 | tuned | 0.6421 | 0.6702 | -0.0281 | 0.6513 | 0.0031 | 0.9807 |
| r5.2 | lstm | S1 | 11 | tuned | 0.8993 | 0.8306 | 0.0687 | 0.8411 | 0.0558 | 0.9964 |
| r5.2 | lstm | S3 | 11 | tuned | 0.5734 | 0.5891 | -0.0157 | 0.5674 | -0.0350 | 0.9834 |
| r5.2 | lstm | S3 | 22 | tuned | 0.5394 | 0.6269 | -0.0875 | 0.5459 | -0.0926 | 0.9750 |

## Variant minus baseline AP on identical test rows

| contrast | dataset | model | protocol | seed | difference | ci_lo | ci_hi | valid_resamples | positive_users |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| no_G3_minus_baseline | r4.2 | xgb | S1 | 11 | -0.0031 | -0.0100 | 0.0015 | 1000 | 52 |
| no_G3_minus_baseline | r4.2 | xgb | S1 | 22 | -0.0011 | -0.0040 | 0.0013 | 1000 | 47 |
| no_G3_minus_baseline | r4.2 | xgb | S1 | 33 | -0.0037 | -0.0094 | 0.0028 | 1000 | 47 |
| no_G3_minus_baseline | r4.2 | xgb | S3 | 11 | 0.0066 | -0.0033 | 0.0244 | 1000 | 14 |
| no_G3_minus_baseline | r4.2 | xgb | S3 | 22 | 0.0031 | -0.0056 | 0.0174 | 1000 | 14 |
| no_G3_minus_baseline | r4.2 | xgb | S2 | 11 | -0.0140 | -0.0635 | 0.0018 | 1000 | 16 |
| no_G3_minus_baseline | r4.2 | xgb | S2 | 22 | -0.0076 | -0.0561 | 0.0060 | 1000 | 14 |
| no_G3_minus_baseline | r4.2 | xgb | S2 | 33 | 0.0143 | -0.0015 | 0.0498 | 1000 | 16 |
| no_G3_minus_baseline | r4.2 | lstm | S1 | 11 | 0.0011 | -0.0169 | 0.0211 | 1000 | 52 |
| no_G3_minus_baseline | r4.2 | lstm | S3 | 11 | -0.0489 | -0.2098 | 0.1472 | 1000 | 14 |
| no_G3_minus_baseline | r5.2 | xgb | S1 | 11 | -0.0005 | -0.0107 | 0.0111 | 1000 | 70 |
| no_G3_minus_baseline | r5.2 | xgb | S1 | 22 | -0.0026 | -0.0075 | 0.0018 | 1000 | 71 |
| no_G3_minus_baseline | r5.2 | xgb | S1 | 33 | -0.0040 | -0.0093 | 0.0011 | 1000 | 72 |
| no_G3_minus_baseline | r5.2 | xgb | S3 | 11 | 0.0152 | 0.0020 | 0.0297 | 1000 | 34 |
| no_G3_minus_baseline | r5.2 | xgb | S3 | 22 | 0.0183 | -0.0027 | 0.0387 | 1000 | 34 |
| no_G3_minus_baseline | r5.2 | xgb | S2 | 11 | 0.0023 | -0.0039 | 0.0125 | 1000 | 20 |
| no_G3_minus_baseline | r5.2 | xgb | S2 | 22 | 0.0543 | 0.0124 | 0.1017 | 1000 | 20 |
| no_G3_minus_baseline | r5.2 | xgb | S2 | 33 | 0.0411 | 0.0155 | 0.0716 | 1000 | 20 |
| no_G3_minus_baseline | r5.2 | lstm | S1 | 11 | 0.0021 | -0.0316 | 0.0363 | 1000 | 70 |
| no_G3_minus_baseline | r5.2 | lstm | S3 | 11 | -0.0785 | -0.1662 | -0.0105 | 1000 | 34 |
| refit_minus_baseline | r4.2 | xgb | S1 | 11 | 0.0094 | 0.0001 | 0.0193 | 1000 | 52 |
| refit_minus_baseline | r4.2 | xgb | S1 | 22 | 0.0035 | -0.0031 | 0.0120 | 1000 | 47 |
| refit_minus_baseline | r4.2 | xgb | S1 | 33 | 0.0072 | -0.0025 | 0.0252 | 1000 | 47 |
| refit_minus_baseline | r4.2 | xgb | S3 | 11 | 0.0018 | -0.0097 | 0.0397 | 1000 | 14 |
| refit_minus_baseline | r4.2 | xgb | S3 | 22 | 0.0019 | -0.0118 | 0.0350 | 1000 | 14 |
| refit_minus_baseline | r5.2 | xgb | S1 | 11 | 0.0302 | 0.0054 | 0.0648 | 1000 | 70 |
| refit_minus_baseline | r5.2 | xgb | S1 | 22 | 0.0068 | -0.0070 | 0.0228 | 1000 | 71 |
| refit_minus_baseline | r5.2 | xgb | S1 | 33 | 0.0107 | -0.0035 | 0.0299 | 1000 | 72 |
| refit_minus_baseline | r5.2 | xgb | S3 | 11 | 0.0303 | -0.0235 | 0.0964 | 1000 | 34 |
| refit_minus_baseline | r5.2 | xgb | S3 | 22 | 0.0433 | 0.0034 | 0.0934 | 1000 | 34 |
| refit_minus_baseline | r4.2 | rf | S1 | 11 | 0.0137 | 0.0055 | 0.0238 | 1000 | 52 |
| refit_minus_baseline | r4.2 | rf | S1 | 22 | 0.0075 | -0.0014 | 0.0170 | 1000 | 47 |
| refit_minus_baseline | r4.2 | rf | S1 | 33 | 0.0037 | -0.0035 | 0.0127 | 1000 | 47 |
| refit_minus_baseline | r4.2 | rf | S3 | 11 | 0.0638 | 0.0109 | 0.1557 | 1000 | 14 |
| refit_minus_baseline | r4.2 | rf | S3 | 22 | 0.0554 | 0.0099 | 0.1311 | 1000 | 14 |
| refit_minus_baseline | r5.2 | rf | S1 | 11 | 0.0258 | 0.0042 | 0.0612 | 1000 | 70 |
| refit_minus_baseline | r5.2 | rf | S1 | 22 | 0.0139 | 0.0022 | 0.0310 | 1000 | 71 |
| refit_minus_baseline | r5.2 | rf | S1 | 33 | 0.0164 | 0.0040 | 0.0355 | 1000 | 72 |
| refit_minus_baseline | r5.2 | rf | S3 | 11 | 0.0067 | -0.0062 | 0.0245 | 1000 | 34 |
| refit_minus_baseline | r5.2 | rf | S3 | 22 | -0.0022 | -0.0192 | 0.0217 | 1000 | 34 |
| class_weight_minus_baseline | r4.2 | lstm | S1 | 11 | -0.0273 | -0.0618 | 0.0048 | 1000 | 52 |
| class_weight_minus_baseline | r4.2 | lstm | S3 | 11 | -0.2644 | -0.3935 | -0.0682 | 1000 | 14 |
| class_weight_minus_baseline | r4.2 | lstm | S3 | 22 | -0.2622 | -0.4427 | -0.0852 | 1000 | 14 |
| class_weight_minus_baseline | r5.2 | lstm | S1 | 11 | 0.0131 | -0.0156 | 0.0436 | 1000 | 70 |
| class_weight_minus_baseline | r5.2 | lstm | S3 | 11 | -0.0618 | -0.1463 | 0.0039 | 1000 | 34 |
| class_weight_minus_baseline | r5.2 | lstm | S3 | 22 | -0.2483 | -0.3631 | -0.1090 | 1000 | 34 |
| tuned_minus_baseline | r4.2 | lstm | S1 | 11 | 0.0414 | 0.0102 | 0.0813 | 1000 | 52 |
| tuned_minus_baseline | r4.2 | lstm | S3 | 11 | -0.0958 | -0.2185 | 0.0773 | 1000 | 14 |
| tuned_minus_baseline | r4.2 | lstm | S3 | 22 | -0.0281 | -0.2535 | 0.1442 | 1000 | 14 |
| tuned_minus_baseline | r5.2 | lstm | S1 | 11 | 0.0687 | 0.0295 | 0.1178 | 1000 | 70 |
| tuned_minus_baseline | r5.2 | lstm | S3 | 11 | -0.0157 | -0.1155 | 0.0670 | 1000 | 34 |
| tuned_minus_baseline | r5.2 | lstm | S3 | 22 | -0.0875 | -0.1908 | 0.0014 | 1000 | 34 |

## XGBoost minus tuned LSTM AP

| dataset | protocol | seed | value_a | value_b | difference | ci_lo | ci_hi |
| --- | --- | --- | --- | --- | --- | --- | --- |
| r4.2 | S1 | 11 | 0.9705 | 0.9307 | 0.0397 | 0.0085 | 0.0740 |
| r4.2 | S3 | 11 | 0.9632 | 0.5521 | 0.4111 | 0.1488 | 0.6363 |
| r4.2 | S3 | 22 | 0.9719 | 0.6421 | 0.3298 | 0.0871 | 0.5631 |
| r5.2 | S1 | 11 | 0.9184 | 0.8993 | 0.0191 | -0.0039 | 0.0456 |
| r5.2 | S3 | 11 | 0.8617 | 0.5734 | 0.2882 | 0.1305 | 0.4099 |
| r5.2 | S3 | 22 | 0.8550 | 0.5394 | 0.3156 | 0.1392 | 0.4637 |

## Matched random versus chronological fitting

Rows are S1 test user-days inside the S3 test period, scored by an S1 model and an S3 model of the same family and seed. The raw difference compares different test cohorts; the matched difference uses identical rows. Baseline S1 fitting ends at the temporal-calibration boundary; refit S1 uses the full outer training partition.

| variant | dataset | model | seed | s1_full_ap | s3_full_ap | raw_difference | s1_on_matched_ap | s3_on_matched_ap | protocol_difference_matched | ci_lo | ci_hi | matched_positive_days | matched_positive_users |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | r4.2 | xgb | 11 | 0.9705 | 0.9632 | 0.0073 | 0.9846 | 0.9445 | 0.0401 | 0.0000 | 0.1198 | 27 | 9 |
| baseline | r4.2 | xgb | 22 | 0.9695 | 0.9719 | -0.0025 | 0.9744 | 0.9673 | 0.0072 | -0.0301 | 0.0592 | 27 | 10 |
| baseline | r4.2 | rf | 11 | 0.9484 | 0.8916 | 0.0569 | 0.9608 | 0.8588 | 0.1020 | 0.0037 | 0.2724 | 27 | 9 |
| baseline | r4.2 | rf | 22 | 0.9537 | 0.9067 | 0.0470 | 0.9627 | 0.8602 | 0.1025 | 0.0000 | 0.2751 | 27 | 10 |
| baseline | r4.2 | lstm | 11 | 0.8894 | 0.6479 | 0.2414 | 0.8728 | 0.7123 | 0.1605 | 0.0060 | 0.3701 | 27 | 9 |
| baseline | r4.2 | lstm | 22 | 0.9339 | 0.6702 | 0.2637 | 0.9440 | 0.6250 | 0.3190 | 0.1068 | 0.5327 | 27 | 10 |
| baseline | r4.2 | gru | 11 | 0.8911 | 0.5311 | 0.3599 | 0.8727 | 0.5732 | 0.2995 | 0.0983 | 0.4740 | 27 | 9 |
| baseline | r4.2 | gru | 22 | 0.9084 | 0.6615 | 0.2469 | 0.9672 | 0.6146 | 0.3526 | 0.0724 | 0.6258 | 27 | 10 |
| baseline | r4.2 | lstm_rf | 11 | 0.8969 | 0.6533 | 0.2436 | 0.8820 | 0.7317 | 0.1504 | 0.0250 | 0.3226 | 27 | 9 |
| baseline | r4.2 | lstm_rf | 22 | 0.9353 | 0.6389 | 0.2964 | 0.9493 | 0.5930 | 0.3563 | 0.1611 | 0.5677 | 27 | 10 |
| baseline | r5.2 | xgb | 11 | 0.9184 | 0.8617 | 0.0567 | 0.8564 | 0.7947 | 0.0617 | -0.0458 | 0.2055 | 60 | 19 |
| baseline | r5.2 | xgb | 22 | 0.9606 | 0.8550 | 0.1056 | 0.9315 | 0.8648 | 0.0667 | 0.0153 | 0.1495 | 47 | 19 |
| baseline | r5.2 | rf | 11 | 0.9056 | 0.8676 | 0.0381 | 0.8417 | 0.7870 | 0.0547 | 0.0011 | 0.1153 | 60 | 19 |
| baseline | r5.2 | rf | 22 | 0.9269 | 0.8690 | 0.0579 | 0.9134 | 0.8690 | 0.0444 | 0.0060 | 0.0974 | 47 | 19 |
| baseline | r5.2 | lstm | 11 | 0.8306 | 0.5891 | 0.2415 | 0.7344 | 0.5454 | 0.1890 | 0.0403 | 0.3360 | 60 | 19 |
| baseline | r5.2 | lstm | 22 | 0.8680 | 0.6269 | 0.2412 | 0.7742 | 0.7265 | 0.0477 | -0.0653 | 0.2222 | 47 | 19 |
| baseline | r5.2 | gru | 11 | 0.8774 | 0.6201 | 0.2573 | 0.8066 | 0.5506 | 0.2560 | 0.0867 | 0.3994 | 60 | 19 |
| baseline | r5.2 | gru | 22 | 0.8826 | 0.6641 | 0.2185 | 0.8325 | 0.6997 | 0.1328 | 0.0525 | 0.2409 | 47 | 19 |
| baseline | r5.2 | lstm_rf | 11 | 0.8606 | 0.5704 | 0.2903 | 0.7719 | 0.5380 | 0.2339 | 0.1206 | 0.3487 | 60 | 19 |
| baseline | r5.2 | lstm_rf | 22 | 0.8649 | 0.5923 | 0.2726 | 0.8096 | 0.6856 | 0.1240 | 0.0204 | 0.2612 | 47 | 19 |
| refit | r4.2 | xgb | 11 | 0.9799 | 0.9650 | 0.0149 | 0.9920 | 0.9707 | 0.0214 | 0.0000 | 0.0643 | 27 | 9 |
| refit | r4.2 | xgb | 22 | 0.9730 | 0.9739 | -0.0009 | 0.9816 | 0.9667 | 0.0149 | -0.0206 | 0.1053 | 27 | 10 |
| refit | r4.2 | rf | 11 | 0.9621 | 0.9553 | 0.0068 | 0.9839 | 0.9374 | 0.0465 | 0.0000 | 0.1106 | 27 | 9 |
| refit | r4.2 | rf | 22 | 0.9612 | 0.9621 | -0.0009 | 0.9825 | 0.9554 | 0.0271 | -0.0018 | 0.0618 | 27 | 10 |
| refit | r5.2 | xgb | 11 | 0.9486 | 0.8920 | 0.0566 | 0.9539 | 0.8227 | 0.1313 | 0.0162 | 0.2534 | 60 | 19 |
| refit | r5.2 | xgb | 22 | 0.9674 | 0.8983 | 0.0691 | 0.9777 | 0.8697 | 0.1080 | 0.0250 | 0.2144 | 47 | 19 |
| refit | r5.2 | rf | 11 | 0.9314 | 0.8743 | 0.0571 | 0.9415 | 0.7980 | 0.1435 | 0.0073 | 0.3144 | 60 | 19 |
| refit | r5.2 | rf | 22 | 0.9408 | 0.8667 | 0.0741 | 0.9578 | 0.8727 | 0.0852 | 0.0102 | 0.1734 | 47 | 19 |

## ROC-AUC versus AP (baseline and user-disjoint means)

| dataset | model | protocol | ap | roc_auc | runs | prevalence |
| --- | --- | --- | --- | --- | --- | --- |
| r4.2 | gru | S1 | 0.9039 | 0.9979 | 3 | 0.0020 |
| r4.2 | gru | S3 | 0.5963 | 0.9942 | 2 | 0.0015 |
| r4.2 | lstm | S1 | 0.9127 | 0.9982 | 3 | 0.0020 |
| r4.2 | lstm | S2 | 0.4705 | 0.9579 | 3 | 0.0019 |
| r4.2 | lstm | S3 | 0.6591 | 0.9911 | 2 | 0.0015 |
| r4.2 | lstm | S4 | 0.6054 | 0.9735 | 3 | 0.0017 |
| r4.2 | lstm_rf | S1 | 0.9182 | 0.9958 | 3 | 0.0020 |
| r4.2 | lstm_rf | S3 | 0.6461 | 0.9898 | 2 | 0.0015 |
| r4.2 | rf | S1 | 0.9539 | 0.9998 | 3 | 0.0020 |
| r4.2 | rf | S3 | 0.8991 | 0.9997 | 2 | 0.0015 |
| r4.2 | xgb | S1 | 0.9707 | 0.9998 | 3 | 0.0020 |
| r4.2 | xgb | S2 | 0.8529 | 0.9896 | 3 | 0.0019 |
| r4.2 | xgb | S3 | 0.9676 | 0.9999 | 2 | 0.0015 |
| r4.2 | xgb | S4 | 0.9471 | 0.9960 | 3 | 0.0017 |
| r5.2 | gru | S1 | 0.8882 | 0.9981 | 3 | 0.0013 |
| r5.2 | gru | S3 | 0.6421 | 0.9726 | 2 | 0.0013 |
| r5.2 | lstm | S1 | 0.8558 | 0.9966 | 3 | 0.0013 |
| r5.2 | lstm | S2 | 0.4054 | 0.9808 | 3 | 0.0013 |
| r5.2 | lstm | S3 | 0.6080 | 0.9776 | 2 | 0.0013 |
| r5.2 | lstm | S4 | 0.3440 | 0.9859 | 3 | 0.0012 |
| r5.2 | lstm_rf | S1 | 0.8735 | 0.9968 | 3 | 0.0013 |
| r5.2 | lstm_rf | S3 | 0.5813 | 0.9770 | 2 | 0.0013 |
| r5.2 | rf | S1 | 0.9225 | 0.9993 | 3 | 0.0013 |
| r5.2 | rf | S3 | 0.8683 | 0.9964 | 2 | 0.0013 |
| r5.2 | xgb | S1 | 0.9436 | 0.9997 | 3 | 0.0013 |
| r5.2 | xgb | S2 | 0.8620 | 0.9986 | 3 | 0.0013 |
| r5.2 | xgb | S3 | 0.8583 | 0.9978 | 2 | 0.0013 |
| r5.2 | xgb | S4 | 0.9051 | 0.9998 | 3 | 0.0012 |

## Interpretation limits

Refit thresholds are in-sample, so only AP and ROC-AUC are reported for refit runs. S3 refits close the validation/calibration gap but keep the seven-day embargo. Removing G3 tests psychometric and organizational proxies; G2 history can still identify users. Six tuning trials are a light search and do not establish an architecture optimum.

Reproduce: `myenv/Scripts/python.exe -m src.bootstrap -m src.revision_study` (resumes completed runs).
