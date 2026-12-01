# Thesis tables (generated; do not edit by hand)

Timed steps: Windows performance mode, plugged in, sleep off, nothing else running. Values are mean ± population std over 5 seeds (42–46). Tables are sorted by mean test accuracy, highest first. No model is selected on the test set; rankings are descriptive.


## D1 – classical ML

Run: `run_D1_ML_2026-11-28_18-42-28`

| Model | Acc (%) | Prec (%) | Rec (%) | F1 (%) | Train time (s) | RAM avg RSS (MB) | RAM max RSS (MB) |
|---|---|---|---|---|---|---|---|
| LogisticRegression | 98.06 ± 0.00 | 97.91 ± 0.00 | 96.86 ± 0.00 | 97.39 ± 0.00 | 0.35 ± 0.00 | 205 ± 0 | 211 ± 0 |
| VotingClassifier | 98.06 ± 0.04 | 97.93 ± 0.07 | 96.85 ± 0.03 | 97.39 ± 0.05 | 2.97 ± 0.29 | 2330 ± 494 | 2566 ± 441 |
| LinearSVC | 97.97 ± 0.00 | 97.76 ± 0.00 | 96.79 ± 0.00 | 97.27 ± 0.00 | 0.16 ± 0.00 | 208 ± 0 | 220 ± 0 |
| SGDClassifier | 97.83 ± 0.05 | 97.82 ± 0.11 | 96.33 ± 0.19 | 97.07 ± 0.07 | 0.03 ± 0.00 | 185 ± 0 | 185 ± 0 |
| auto_model | 97.52 ± 0.07 | 96.03 ± 0.06 | 97.37 ± 0.20 | 96.69 ± 0.10 | 41.72 ± 1.41 | 5807 ± 11 | 6520 ± 63 |
| MultinomialNB | 97.03 ± 0.00 | 97.40 ± 0.00 | 94.57 ± 0.00 | 95.96 ± 0.00 | 0.01 ± 0.00 | 176 ± 0 | 176 ± 0 |
| RandomForestClassifier | 96.67 ± 0.15 | 96.17 ± 0.22 | 94.86 ± 0.26 | 95.51 ± 0.21 | 1.65 ± 0.06 | 247 ± 7 | 267 ± 5 |
| GaussianNB | 96.12 ± 0.00 | 92.96 ± 0.00 | 96.94 ± 0.00 | 94.91 ± 0.00 | 1.08 ± 0.04 | 2061 ± 34 | 2833 ± 0 |


## D1 – deep learning

Run: `run_D1_DL_2026-11-29_20-11-28`

| Model | Acc (%) | Prec (%) | Rec (%) | F1 (%) | Train time (s) | Epoch time (s) | Epochs trained | RAM avg RSS (MB) | Peak VRAM (MB) |
|---|---|---|---|---|---|---|---|---|---|
| cnn | 97.81 ± 0.29 | 96.90 ± 1.15 | 97.28 ± 0.96 | 97.08 ± 0.38 | 4.3 ± 0.4 | 0.79 | 5.4 | 1788 ± 0 | 459 ± 0 |
| auto_model | 97.72 ± 0.28 | 96.43 ± 1.36 | 97.54 ± 1.03 | 96.97 ± 0.35 | 19.4 ± 2.9 | 3.59 | 5.4 | 1794 ± 4 | 3205 ± 0 |
| text_cnn | 97.69 ± 0.45 | 96.44 ± 1.41 | 97.43 ± 0.80 | 96.92 ± 0.57 | 6.7 ± 1.3 | 1.24 | 5.4 | 1789 ± 1 | 409 ± 0 |
| gru | 97.52 ± 0.18 | 96.78 ± 0.92 | 96.57 ± 1.08 | 96.67 ± 0.25 | 6.1 ± 0.5 | 1.05 | 5.8 | 1788 ± 0 | 2069 ± 0 |
| hybrid | 97.41 ± 0.21 | 96.71 ± 0.77 | 96.34 ± 1.26 | 96.52 ± 0.31 | 4.1 ± 0.3 | 0.78 | 5.2 | 1787 ± 0 | 459 ± 0 |
| cnn_lstm | 97.39 ± 0.34 | 96.43 ± 1.10 | 96.60 ± 0.89 | 96.51 ± 0.44 | 4.6 ± 0.9 | 0.79 | 5.8 | 1794 ± 3 | 695 ± 0 |
| lstm | 96.19 ± 0.95 | 95.23 ± 1.11 | 94.52 ± 1.57 | 94.87 ± 1.30 | 13.3 ± 2.5 | 1.58 | 8.4 | 1786 ± 2 | 2571 ± 0 |
| bilstm | 96.19 ± 0.12 | 94.93 ± 1.48 | 94.90 ± 1.41 | 94.90 ± 0.12 | 19.9 ± 2.2 | 2.93 | 6.8 | 1788 ± 1 | 3587 ± 0 |
| stacked_lstm | 95.28 ± 0.48 | 93.28 ± 1.93 | 94.22 ± 1.09 | 93.72 ± 0.56 | 26.5 ± 3.6 | 3.08 | 8.6 | 1792 ± 4 | 2587 ± 0 |


## D2 – classical ML

Run: `run_D2_ML_2026-11-29_02-38-30`

| Model | Acc (%) | Prec (%) | Rec (%) | F1 (%) | Train time (s) | RAM avg RSS (MB) | RAM max RSS (MB) |
|---|---|---|---|---|---|---|---|
| VotingClassifier | 98.80 ± 0.01 | 98.72 ± 0.01 | 98.98 ± 0.01 | 98.85 ± 0.01 | 13.64 ± 0.23 | 2826 ± 484 | 3115 ± 463 |
| auto_model | 98.78 ± 0.03 | 98.34 ± 0.04 | 99.34 ± 0.04 | 98.84 ± 0.03 | 127.08 ± 1.53 | 13280 ± 1088 | 14491 ± 1312 |
| LinearSVC | 98.63 ± 0.00 | 98.50 ± 0.00 | 98.88 ± 0.00 | 98.69 ± 0.00 | 0.88 ± 0.00 | 336 ± 1 | 343 ± 1 |
| LogisticRegression | 98.59 ± 0.00 | 98.51 ± 0.00 | 98.79 ± 0.00 | 98.65 ± 0.00 | 3.87 ± 0.02 | 331 ± 0 | 332 ± 0 |
| SGDClassifier | 98.49 ± 0.02 | 98.15 ± 0.05 | 98.97 ± 0.05 | 98.56 ± 0.01 | 0.14 ± 0.00 | 248 ± 0 | 248 ± 0 |
| RandomForestClassifier | 98.39 ± 0.02 | 97.91 ± 0.03 | 99.03 ± 0.02 | 98.46 ± 0.02 | 11.63 ± 0.28 | 486 ± 6 | 564 ± 8 |
| GaussianNB | 96.66 ± 0.00 | 95.91 ± 0.00 | 97.76 ± 0.00 | 96.83 ± 0.00 | 5.97 ± 0.10 | 10403 ± 78 | 14285 ± 1 |
| MultinomialNB | 96.08 ± 0.00 | 98.78 ± 0.00 | 93.64 ± 0.00 | 96.14 ± 0.00 | 0.02 ± 0.00 | 233 ± 0 | 233 ± 0 |


## D2 – deep learning

Run: `run_D2_DL_2026-11-30_13-19-15`

| Model | Acc (%) | Prec (%) | Rec (%) | F1 (%) | Train time (s) | Epoch time (s) | Epochs trained | RAM avg RSS (MB) | Peak VRAM (MB) |
|---|---|---|---|---|---|---|---|---|---|
| cnn | 98.90 ± 0.06 | 98.84 ± 0.24 | 99.05 ± 0.15 | 98.95 ± 0.06 | 21.6 ± 2.8 | 3.72 | 5.8 | 2143 ± 0 | 477 ± 0 |
| gru | 98.87 ± 0.13 | 98.82 ± 0.27 | 99.01 ± 0.34 | 98.92 ± 0.12 | 27.8 ± 2.5 | 5.15 | 5.4 | 2148 ± 3 | 2088 ± 0 |
| hybrid | 98.79 ± 0.22 | 98.96 ± 0.26 | 98.72 ± 0.67 | 98.84 ± 0.22 | 17.1 ± 1.9 | 3.88 | 4.4 | 2143 ± 0 | 478 ± 0 |
| text_cnn | 98.77 ± 0.12 | 98.59 ± 0.42 | 99.07 ± 0.35 | 98.83 ± 0.11 | 40.1 ± 6.3 | 8.36 | 4.8 | 2143 ± 0 | 480 ± 0 |
| auto_model | 98.70 ± 0.14 | 98.97 ± 0.29 | 98.54 ± 0.53 | 98.76 ± 0.14 | 92.3 ± 0.4 | 18.45 | 5.0 | 2145 ± 0 | 3223 ± 0 |
| cnn_lstm | 98.64 ± 0.05 | 98.39 ± 0.17 | 99.03 ± 0.10 | 98.71 ± 0.05 | 24.0 ± 3.0 | 3.87 | 6.2 | 2146 ± 1 | 477 ± 0 |
| bilstm | 98.51 ± 0.19 | 98.38 ± 0.35 | 98.78 ± 0.43 | 98.58 ± 0.18 | 94.7 ± 17.8 | 15.28 | 6.2 | 2144 ± 0 | 3606 ± 0 |
| lstm | 98.42 ± 0.09 | 98.15 ± 0.34 | 98.84 ± 0.23 | 98.50 ± 0.09 | 60.7 ± 9.0 | 7.77 | 7.8 | 2144 ± 0 | 2590 ± 0 |
| stacked_lstm | 98.35 ± 0.12 | 98.32 ± 0.24 | 98.52 ± 0.38 | 98.42 ± 0.12 | 116.3 ± 15.6 | 15.30 | 7.6 | 2145 ± 0 | 2607 ± 0 |


## Cross-dataset generalization (novel subset: max cosine similarity < 0.90 to the source training set)

Metadata-neutral = the four metadata columns of the ML models replaced by source-train means; the DL models use text only. D2's text field contains no URL/HTML/IP signal, so three of the four metadata columns are constant 0 in D2.


### D1 → D2

Target test emails 16416, exact overlap removed 0, evaluated 16416; near-duplicates (cos ≥ 0.90): 2.35%; novel subset n = 16031.

| Family | Model | Novel acc (%) | Novel F1 (%) | Novel acc, metadata neutral (%) | All acc (%) |
|---|---|---|---|---|---|
| ML | SGDClassifier | 89.43 | 89.58 | 89.45 | 89.67 |
| ML | VotingClassifier | 88.97 | 89.10 | 88.82 | 89.23 |
| ML | LinearSVC | 88.26 | 88.35 | 88.27 | 88.54 |
| ML | LogisticRegression | 88.21 | 88.23 | 88.20 | 88.49 |
| ML | auto_model | 87.19 | 88.38 | 82.27 | 87.46 |
| ML | GaussianNB | 86.58 | 86.67 | 86.58 | 86.88 |
| ML | RandomForestClassifier | 85.12 | 86.58 | 87.44 | 85.42 |
| ML | MultinomialNB | 82.45 | 80.53 | 82.52 | 82.80 |
| DL | gru | 92.30 | 92.74 | n/a (text only) | 92.46 |
| DL | auto_model | 91.02 | 91.22 | n/a (text only) | 91.22 |
| DL | cnn_lstm | 90.77 | 90.83 | n/a (text only) | 90.95 |
| DL | hybrid | 89.93 | 90.19 | n/a (text only) | 90.16 |
| DL | cnn | 89.78 | 89.91 | n/a (text only) | 90.01 |
| DL | text_cnn | 88.36 | 89.74 | n/a (text only) | 88.63 |
| DL | lstm | 87.99 | 88.95 | n/a (text only) | 88.27 |
| DL | bilstm | 87.49 | 88.81 | n/a (text only) | 87.76 |
| DL | stacked_lstm | 86.03 | 87.44 | n/a (text only) | 86.31 |


### D2 → D1

Target test emails 3503, exact overlap removed 2, evaluated 3501; near-duplicates (cos ≥ 0.90): 54.78%; novel subset n = 1583.

| Family | Model | Novel acc (%) | Novel F1 (%) | Novel acc, metadata neutral (%) | All acc (%) |
|---|---|---|---|---|---|
| ML | MultinomialNB | 95.01 | 92.37 | 95.01 | 94.37 |
| ML | LogisticRegression | 93.75 | 91.40 | 93.75 | 97.09 |
| ML | VotingClassifier | 93.68 | 91.35 | 93.68 | 97.06 |
| ML | LinearSVC | 93.11 | 90.61 | 93.18 | 96.77 |
| ML | SGDClassifier | 91.16 | 88.22 | 91.16 | 95.37 |
| ML | GaussianNB | 89.96 | 86.58 | 89.96 | 93.23 |
| ML | auto_model | 86.86 | 83.65 | 86.92 | 93.37 |
| ML | RandomForestClassifier | 84.97 | 81.69 | 84.97 | 92.35 |
| DL | cnn | 92.67 | 89.79 | n/a (text only) | 95.09 |
| DL | hybrid | 92.61 | 89.37 | n/a (text only) | 94.29 |
| DL | text_cnn | 92.36 | 88.57 | n/a (text only) | 93.29 |
| DL | cnn_lstm | 90.97 | 85.91 | n/a (text only) | 91.57 |
| DL | auto_model | 88.95 | 81.79 | n/a (text only) | 88.66 |
| DL | gru | 88.50 | 84.83 | n/a (text only) | 93.46 |
| DL | bilstm | 87.05 | 81.48 | n/a (text only) | 90.69 |
| DL | lstm | 86.23 | 77.94 | n/a (text only) | 87.52 |
| DL | stacked_lstm | 76.56 | 71.13 | n/a (text only) | 85.92 |
