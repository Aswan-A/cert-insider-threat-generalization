# Withheld-scenario controls

countmatched (CPU): for every release, protocol (S1 seeds 11/22/33, S3 seeds 11/22) and
scenario k, XGBoost (baseline settings, CPU histogram) is fitted three ways on the frozen fit
rows: full; withheld (all malicious days of k removed, as in scenario_generalization); and
count-matched, which removes up to the same share of malicious fit days from every scenario by
dropping whole insiders in random order (an insider is skipped if it would overshoot), so the number of
removed positives matches the withheld model while scenario k stays represented. AP on k uses
all test negatives plus k's positives.

labelfree (GPU for the autoencoder): Isolation Forest, the dense autoencoder and the largest
user z-score, with the two learned scores fitted either on all unlabelled fit rows (as in the
paper) or on the benign fit rows only (every malicious fit day removed using the ground truth,
so no attack is present in training). Besides AP, recall and precision at alert budgets of
0.1% and 1% of test user-days are reported, overall and per scenario.

Both write to reports/scenario_holdout_extensions/controls/.


## Count-matched removal (35 cases)

Withheld AP 0.001-0.092; count-matched AP 0.093-0.924; full AP 0.156-0.989. Count-matched above withheld in 35 of 35 cases; paired interval above zero in 35.

| dataset | protocol | scenario | removed_withheld | removed_matched | scenario_fit_days_kept_matched | full_ap | withheld_ap | matched_ap | withheld_recall_at_0.01 | matched_recall_at_0.01 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r4.2 | S1 | 1 | 63.0000 | 59.3333 | 57.3333 | 0.6802 | 0.0192 | 0.6357 | 0.4081 | 1.0000 |
| r4.2 | S1 | 2 | 537.3333 | 527.0000 | 82.6667 | 0.9865 | 0.0075 | 0.6387 | 0.0818 | 0.8918 |
| r4.2 | S1 | 3 | 26.3333 | 22.3333 | 25.6667 | 0.2388 | 0.0074 | 0.2181 | 0.4515 | 0.9091 |
| r4.2 | S3 | 1 | 54.0000 | 51.5000 | 49.0000 | 0.7121 | 0.0437 | 0.6368 | 0.7500 | 1.0000 |
| r4.2 | S3 | 2 | 487.0000 | 479.0000 | 74.5000 | 0.9722 | 0.0042 | 0.6570 | 0.0417 | 0.8993 |
| r4.2 | S3 | 3 | 32.0000 | 29.5000 | 32.0000 | 0.2498 | 0.0073 | 0.2162 | 0.2500 | 1.0000 |
| r5.2 | S1 | 1 | 53.3333 | 49.6667 | 50.3333 | 0.5400 | 0.0089 | 0.5585 | 0.6517 | 0.9744 |
| r5.2 | S1 | 2 | 547.0000 | 542.3333 | 167.0000 | 0.9196 | 0.0022 | 0.6109 | 0.0439 | 0.8551 |
| r5.2 | S1 | 3 | 10.6667 | 5.3333 | 10.6667 | 0.5571 | 0.0103 | 0.5508 | 0.9167 | 0.9167 |
| r5.2 | S1 | 4 | 170.3333 | 165.3333 | 133.6667 | 0.8980 | 0.0019 | 0.8923 | 0.0492 | 0.9680 |
| r5.2 | S3 | 1 | 40.0000 | 37.0000 | 38.0000 | 0.4219 | 0.0666 | 0.4232 | 0.7000 | 1.0000 |
| r5.2 | S3 | 2 | 533.0000 | 526.5000 | 102.0000 | 0.7324 | 0.0017 | 0.1093 | 0.0275 | 0.6593 |
| r5.2 | S3 | 3 | 10.0000 | 9.0000 | 10.0000 | 0.7461 | 0.0052 | 0.7546 | 0.9167 | 1.0000 |
| r5.2 | S3 | 4 | 70.0000 | 65.0000 | 64.5000 | 0.8228 | 0.0068 | 0.8060 | 0.0813 | 0.9531 |

## Label-free scores (mean over seeds)

| dataset | protocol | score | training | scope | positives | chance | ap | roc_auc | recall_at_0.001 | precision_at_0.001 | recall_at_0.01 | precision_at_0.01 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r4.2 | S1 | autoencoder | all_fit_rows | all | 197.0000 | 0.0020 | 0.0071 | 0.8083 | 0.0085 | 0.0165 | 0.0592 | 0.0116 |
| r4.2 | S1 | autoencoder | all_fit_rows | scenario 1 | 13.6667 | 0.0001 | 0.0085 | 0.9870 | 0.0951 | 0.0132 | 0.6149 | 0.0083 |
| r4.2 | S1 | autoencoder | all_fit_rows | scenario 2 | 175.0000 | 0.0017 | 0.0047 | 0.7897 | 0.0000 | 0.0000 | 0.0076 | 0.0013 |
| r4.2 | S1 | autoencoder | all_fit_rows | scenario 3 | 8.3333 | 0.0001 | 0.0019 | 0.9050 | 0.0333 | 0.0033 | 0.2773 | 0.0023 |
| r4.2 | S1 | autoencoder | benign_fit_rows | all | 197.0000 | 0.0020 | 0.0074 | 0.8092 | 0.0051 | 0.0099 | 0.0643 | 0.0126 |
| r4.2 | S1 | autoencoder | benign_fit_rows | scenario 1 | 13.6667 | 0.0001 | 0.0104 | 0.9870 | 0.0694 | 0.0099 | 0.6357 | 0.0087 |
| r4.2 | S1 | autoencoder | benign_fit_rows | scenario 2 | 175.0000 | 0.0017 | 0.0047 | 0.7906 | 0.0000 | 0.0000 | 0.0115 | 0.0020 |
| r4.2 | S1 | autoencoder | benign_fit_rows | scenario 3 | 8.3333 | 0.0001 | 0.0017 | 0.9099 | 0.0000 | 0.0000 | 0.2409 | 0.0020 |
| r4.2 | S1 | isolation_forest | all_fit_rows | all | 197.0000 | 0.0020 | 0.0079 | 0.8598 | 0.0051 | 0.0099 | 0.0508 | 0.0100 |
| r4.2 | S1 | isolation_forest | all_fit_rows | scenario 1 | 13.6667 | 0.0001 | 0.0016 | 0.9434 | 0.0000 | 0.0000 | 0.0673 | 0.0010 |
| r4.2 | S1 | isolation_forest | all_fit_rows | scenario 2 | 175.0000 | 0.0017 | 0.0056 | 0.8517 | 0.0000 | 0.0000 | 0.0362 | 0.0063 |
| r4.2 | S1 | isolation_forest | all_fit_rows | scenario 3 | 8.3333 | 0.0001 | 0.0188 | 0.8888 | 0.1470 | 0.0099 | 0.3576 | 0.0027 |
| r4.2 | S1 | isolation_forest | benign_fit_rows | all | 197.0000 | 0.0020 | 0.0090 | 0.8646 | 0.0051 | 0.0099 | 0.0491 | 0.0096 |
| r4.2 | S1 | isolation_forest | benign_fit_rows | scenario 1 | 13.6667 | 0.0001 | 0.0014 | 0.9405 | 0.0000 | 0.0000 | 0.0673 | 0.0010 |
| r4.2 | S1 | isolation_forest | benign_fit_rows | scenario 2 | 175.0000 | 0.0017 | 0.0058 | 0.8574 | 0.0000 | 0.0000 | 0.0362 | 0.0063 |
| r4.2 | S1 | isolation_forest | benign_fit_rows | scenario 3 | 8.3333 | 0.0001 | 0.0346 | 0.8894 | 0.1470 | 0.0099 | 0.3242 | 0.0023 |
| r4.2 | S1 | max_user_z | none | all | 197.0000 | 0.0020 | 0.0044 | 0.7700 | 0.0051 | 0.0099 | 0.0203 | 0.0040 |
| r4.2 | S1 | max_user_z | none | scenario 1 | 13.6667 | 0.0001 | 0.0010 | 0.7707 | 0.0465 | 0.0066 | 0.1186 | 0.0017 |
| r4.2 | S1 | max_user_z | none | scenario 2 | 175.0000 | 0.0017 | 0.0037 | 0.7647 | 0.0000 | 0.0000 | 0.0057 | 0.0010 |
| r4.2 | S1 | max_user_z | none | scenario 3 | 8.3333 | 0.0001 | 0.0012 | 0.8841 | 0.0303 | 0.0033 | 0.1773 | 0.0013 |
| r4.2 | S3 | autoencoder | all_fit_rows | all | 156.0000 | 0.0015 | 0.0051 | 0.8179 | 0.0064 | 0.0099 | 0.0385 | 0.0059 |
| r4.2 | S3 | autoencoder | all_fit_rows | scenario 1 | 8.0000 | 0.0001 | 0.0127 | 0.9910 | 0.1250 | 0.0099 | 0.6875 | 0.0055 |
| r4.2 | S3 | autoencoder | all_fit_rows | scenario 2 | 144.0000 | 0.0014 | 0.0037 | 0.8062 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| r4.2 | S3 | autoencoder | all_fit_rows | scenario 3 | 4.0000 | 0.0000 | 0.0006 | 0.8919 | 0.0000 | 0.0000 | 0.1250 | 0.0005 |
| r4.2 | S3 | autoencoder | benign_fit_rows | all | 156.0000 | 0.0015 | 0.0047 | 0.8153 | 0.0064 | 0.0099 | 0.0385 | 0.0059 |
| r4.2 | S3 | autoencoder | benign_fit_rows | scenario 1 | 8.0000 | 0.0001 | 0.0085 | 0.9911 | 0.1250 | 0.0099 | 0.6875 | 0.0055 |
| r4.2 | S3 | autoencoder | benign_fit_rows | scenario 2 | 144.0000 | 0.0014 | 0.0035 | 0.8035 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| r4.2 | S3 | autoencoder | benign_fit_rows | scenario 3 | 4.0000 | 0.0000 | 0.0005 | 0.8888 | 0.0000 | 0.0000 | 0.1250 | 0.0005 |
| r4.2 | S3 | isolation_forest | all_fit_rows | all | 156.0000 | 0.0015 | 0.0056 | 0.8735 | 0.0000 | 0.0000 | 0.0096 | 0.0015 |
| r4.2 | S3 | isolation_forest | all_fit_rows | scenario 1 | 8.0000 | 0.0001 | 0.0019 | 0.9760 | 0.0000 | 0.0000 | 0.0625 | 0.0005 |
| r4.2 | S3 | isolation_forest | all_fit_rows | scenario 2 | 144.0000 | 0.0014 | 0.0049 | 0.8678 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| r4.2 | S3 | isolation_forest | all_fit_rows | scenario 3 | 4.0000 | 0.0000 | 0.0006 | 0.8751 | 0.0000 | 0.0000 | 0.2500 | 0.0010 |
| r4.2 | S3 | isolation_forest | benign_fit_rows | all | 156.0000 | 0.0015 | 0.0057 | 0.8747 | 0.0000 | 0.0000 | 0.0064 | 0.0010 |
| r4.2 | S3 | isolation_forest | benign_fit_rows | scenario 1 | 8.0000 | 0.0001 | 0.0018 | 0.9755 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| r4.2 | S3 | isolation_forest | benign_fit_rows | scenario 2 | 144.0000 | 0.0014 | 0.0050 | 0.8690 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| r4.2 | S3 | isolation_forest | benign_fit_rows | scenario 3 | 4.0000 | 0.0000 | 0.0006 | 0.8765 | 0.0000 | 0.0000 | 0.2500 | 0.0010 |
| r4.2 | S3 | max_user_z | none | all | 156.0000 | 0.0015 | 0.0044 | 0.7998 | 0.0128 | 0.0198 | 0.0385 | 0.0059 |
| r4.2 | S3 | max_user_z | none | scenario 1 | 8.0000 | 0.0001 | 0.0015 | 0.8095 | 0.1250 | 0.0099 | 0.1250 | 0.0010 |
| r4.2 | S3 | max_user_z | none | scenario 2 | 144.0000 | 0.0014 | 0.0037 | 0.7967 | 0.0000 | 0.0000 | 0.0278 | 0.0040 |
| r4.2 | S3 | max_user_z | none | scenario 3 | 4.0000 | 0.0000 | 0.0028 | 0.8931 | 0.2500 | 0.0099 | 0.2500 | 0.0010 |
| r5.2 | S1 | autoencoder | all_fit_rows | all | 261.0000 | 0.0013 | 0.0064 | 0.8512 | 0.0102 | 0.0129 | 0.0907 | 0.0114 |
| r5.2 | S1 | autoencoder | all_fit_rows | scenario 1 | 16.0000 | 0.0001 | 0.0036 | 0.9775 | 0.0590 | 0.0048 | 0.4718 | 0.0035 |
| r5.2 | S1 | autoencoder | all_fit_rows | scenario 2 | 167.3333 | 0.0008 | 0.0022 | 0.8052 | 0.0040 | 0.0032 | 0.0159 | 0.0013 |
| r5.2 | S1 | autoencoder | all_fit_rows | scenario 3 | 3.3333 | 0.0000 | 0.0004 | 0.9746 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| r5.2 | S1 | autoencoder | all_fit_rows | scenario 4 | 74.3333 | 0.0004 | 0.0042 | 0.9223 | 0.0129 | 0.0048 | 0.1857 | 0.0066 |
| r5.2 | S1 | autoencoder | benign_fit_rows | all | 261.0000 | 0.0013 | 0.0067 | 0.8524 | 0.0115 | 0.0145 | 0.0958 | 0.0121 |
| r5.2 | S1 | autoencoder | benign_fit_rows | scenario 1 | 16.0000 | 0.0001 | 0.0041 | 0.9769 | 0.0590 | 0.0048 | 0.5107 | 0.0040 |
| r5.2 | S1 | autoencoder | benign_fit_rows | scenario 2 | 167.3333 | 0.0008 | 0.0022 | 0.8061 | 0.0040 | 0.0032 | 0.0158 | 0.0013 |
| r5.2 | S1 | autoencoder | benign_fit_rows | scenario 3 | 3.3333 | 0.0000 | 0.0004 | 0.9694 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| r5.2 | S1 | autoencoder | benign_fit_rows | scenario 4 | 74.3333 | 0.0004 | 0.0046 | 0.9247 | 0.0174 | 0.0064 | 0.1923 | 0.0069 |
| r5.2 | S1 | isolation_forest | all_fit_rows | all | 261.0000 | 0.0013 | 0.0052 | 0.8812 | 0.0026 | 0.0032 | 0.0434 | 0.0055 |
| r5.2 | S1 | isolation_forest | all_fit_rows | scenario 1 | 16.0000 | 0.0001 | 0.0006 | 0.9242 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| r5.2 | S1 | isolation_forest | all_fit_rows | scenario 2 | 167.3333 | 0.0008 | 0.0036 | 0.8943 | 0.0019 | 0.0016 | 0.0438 | 0.0035 |
| r5.2 | S1 | isolation_forest | all_fit_rows | scenario 3 | 3.3333 | 0.0000 | 0.0008 | 0.9842 | 0.0000 | 0.0000 | 0.3333 | 0.0005 |
| r5.2 | S1 | isolation_forest | all_fit_rows | scenario 4 | 74.3333 | 0.0004 | 0.0012 | 0.8378 | 0.0048 | 0.0016 | 0.0404 | 0.0015 |
| r5.2 | S1 | isolation_forest | benign_fit_rows | all | 261.0000 | 0.0013 | 0.0052 | 0.8796 | 0.0026 | 0.0032 | 0.0473 | 0.0060 |
| r5.2 | S1 | isolation_forest | benign_fit_rows | scenario 1 | 16.0000 | 0.0001 | 0.0006 | 0.9274 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| r5.2 | S1 | isolation_forest | benign_fit_rows | scenario 2 | 167.3333 | 0.0008 | 0.0037 | 0.8940 | 0.0019 | 0.0016 | 0.0477 | 0.0039 |
| r5.2 | S1 | isolation_forest | benign_fit_rows | scenario 3 | 3.3333 | 0.0000 | 0.0011 | 0.9867 | 0.0000 | 0.0000 | 0.4167 | 0.0006 |
| r5.2 | S1 | isolation_forest | benign_fit_rows | scenario 4 | 74.3333 | 0.0004 | 0.0012 | 0.8320 | 0.0042 | 0.0016 | 0.0404 | 0.0015 |
| r5.2 | S1 | max_user_z | none | all | 261.0000 | 0.0013 | 0.0035 | 0.7833 | 0.0000 | 0.0000 | 0.0243 | 0.0031 |
| r5.2 | S1 | max_user_z | none | scenario 1 | 16.0000 | 0.0001 | 0.0002 | 0.7236 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| r5.2 | S1 | max_user_z | none | scenario 2 | 167.3333 | 0.0008 | 0.0016 | 0.7369 | 0.0000 | 0.0000 | 0.0099 | 0.0008 |
| r5.2 | S1 | max_user_z | none | scenario 3 | 3.3333 | 0.0000 | 0.0001 | 0.9119 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| r5.2 | S1 | max_user_z | none | scenario 4 | 74.3333 | 0.0004 | 0.0024 | 0.8952 | 0.0000 | 0.0000 | 0.0624 | 0.0023 |
| r5.2 | S3 | autoencoder | all_fit_rows | all | 272.0000 | 0.0013 | 0.0109 | 0.9165 | 0.0165 | 0.0216 | 0.1066 | 0.0139 |
| r5.2 | S3 | autoencoder | all_fit_rows | scenario 1 | 15.0000 | 0.0001 | 0.0065 | 0.9843 | 0.2333 | 0.0168 | 0.4667 | 0.0034 |
| r5.2 | S3 | autoencoder | all_fit_rows | scenario 2 | 91.0000 | 0.0004 | 0.0019 | 0.8875 | 0.0000 | 0.0000 | 0.0220 | 0.0010 |
| r5.2 | S3 | autoencoder | all_fit_rows | scenario 3 | 6.0000 | 0.0000 | 0.0004 | 0.9596 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| r5.2 | S3 | autoencoder | all_fit_rows | scenario 4 | 160.0000 | 0.0008 | 0.0078 | 0.9251 | 0.0063 | 0.0048 | 0.1250 | 0.0096 |
| r5.2 | S3 | autoencoder | benign_fit_rows | all | 272.0000 | 0.0013 | 0.0107 | 0.9104 | 0.0092 | 0.0120 | 0.1287 | 0.0168 |
| r5.2 | S3 | autoencoder | benign_fit_rows | scenario 1 | 15.0000 | 0.0001 | 0.0059 | 0.9812 | 0.1000 | 0.0072 | 0.5667 | 0.0041 |
| r5.2 | S3 | autoencoder | benign_fit_rows | scenario 2 | 91.0000 | 0.0004 | 0.0018 | 0.8823 | 0.0000 | 0.0000 | 0.0220 | 0.0010 |
| r5.2 | S3 | autoencoder | benign_fit_rows | scenario 3 | 6.0000 | 0.0000 | 0.0005 | 0.9615 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| r5.2 | S3 | autoencoder | benign_fit_rows | scenario 4 | 160.0000 | 0.0008 | 0.0077 | 0.9179 | 0.0063 | 0.0048 | 0.1531 | 0.0118 |
| r5.2 | S3 | isolation_forest | all_fit_rows | all | 272.0000 | 0.0013 | 0.0045 | 0.8661 | 0.0037 | 0.0048 | 0.0129 | 0.0017 |
| r5.2 | S3 | isolation_forest | all_fit_rows | scenario 1 | 15.0000 | 0.0001 | 0.0012 | 0.9441 | 0.0667 | 0.0048 | 0.1000 | 0.0007 |
| r5.2 | S3 | isolation_forest | all_fit_rows | scenario 2 | 91.0000 | 0.0004 | 0.0020 | 0.8982 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| r5.2 | S3 | isolation_forest | all_fit_rows | scenario 3 | 6.0000 | 0.0000 | 0.0012 | 0.9858 | 0.0000 | 0.0000 | 0.3333 | 0.0010 |
| r5.2 | S3 | isolation_forest | all_fit_rows | scenario 4 | 160.0000 | 0.0008 | 0.0021 | 0.8360 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| r5.2 | S3 | isolation_forest | benign_fit_rows | all | 272.0000 | 0.0013 | 0.0044 | 0.8601 | 0.0018 | 0.0024 | 0.0110 | 0.0014 |
| r5.2 | S3 | isolation_forest | benign_fit_rows | scenario 1 | 15.0000 | 0.0001 | 0.0015 | 0.9413 | 0.0333 | 0.0024 | 0.0667 | 0.0005 |
| r5.2 | S3 | isolation_forest | benign_fit_rows | scenario 2 | 91.0000 | 0.0004 | 0.0020 | 0.9023 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| r5.2 | S3 | isolation_forest | benign_fit_rows | scenario 3 | 6.0000 | 0.0000 | 0.0010 | 0.9821 | 0.0000 | 0.0000 | 0.3333 | 0.0010 |
| r5.2 | S3 | isolation_forest | benign_fit_rows | scenario 4 | 160.0000 | 0.0008 | 0.0020 | 0.8238 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| r5.2 | S3 | max_user_z | none | all | 272.0000 | 0.0013 | 0.0063 | 0.8453 | 0.0074 | 0.0096 | 0.0846 | 0.0111 |
| r5.2 | S3 | max_user_z | none | scenario 1 | 15.0000 | 0.0001 | 0.0003 | 0.7683 | 0.0000 | 0.0000 | 0.0667 | 0.0005 |
| r5.2 | S3 | max_user_z | none | scenario 2 | 91.0000 | 0.0004 | 0.0010 | 0.7701 | 0.0000 | 0.0000 | 0.0220 | 0.0010 |
| r5.2 | S3 | max_user_z | none | scenario 3 | 6.0000 | 0.0000 | 0.0005 | 0.9174 | 0.0000 | 0.0000 | 0.1667 | 0.0005 |
| r5.2 | S3 | max_user_z | none | scenario 4 | 160.0000 | 0.0008 | 0.0056 | 0.8926 | 0.0125 | 0.0096 | 0.1187 | 0.0091 |
