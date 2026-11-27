# SPEC: Phishing email detection, full re-run under one fair and reproducible protocol (v3)

Datasets: D1 = Chakraborty (2023), `Phishing_Email.csv`, 18,650 raw rows (md5 8e5c53e1dc4d28d6a6163148c7959d5b);
D2 = Alam (2024), `phishing_email.csv`, 82,486 raw rows (md5 755efff8c9c0f624a0e8134bd3125775).
Everything below applies identically to D1 and D2 and to classical ML and deep learning (DL).
The prompts in `prompts/` implement these rules. If a rule here and a prompt disagree, the prompt is wrong: fix the prompt.

## 0. Global rules
- 0.1 GLOBAL_SEED = 42. SEEDS = [42, 43, 44, 45, 46].
- 0.2 Every random component has an explicit seed (splits, Optuna sampler, subsampling, sklearn `random_state`, numpy, python `random`, torch incl. `cudnn.deterministic=True`, `cudnn.benchmark=False`). No `random_state=None`.
- 0.3 The test set is never used for any decision (hyperparameters, early stopping, model selection, vectorizer fitting).
- 0.4 The agent writes every script in every run (that is the point of the study). Agent-written scripts, this SPEC, the prompts and a run manifest with the MD5 of every generated file are stored in the run folder. The prompts specify explicitly the details that made v2 runs differ (forward pass, early stopping, seeds, splits). Small differences between the generated code of two runs are accepted and documented, not frozen. Within one run, the five seeds use the same generated script.
- 0.5 A technical failure is re-run with the same seed. A result is never re-run because it looks bad. All results are reported as obtained.

## 1. Data
- 1.1 Cleaning (prompts/clean_prompt.md): normalized text (lowercase, whitespace); remove unmappable, empty, conflicting-label and exact-duplicate rows, in that order; counts reported.
- 1.2 Stratified 80/20 split, random_state=42, on the cleaned data; a text hash assertion proves no train/test overlap.
- 1.3 Validation positions: stratified 10% of the training rows (random_state=42), saved as val_idx. Training matrices still contain all training rows.
- 1.4 All fitting (TF-IDF, MinMaxScaler, Tokenizer) uses training rows only.
- 1.5 Cross-dataset (D1->D2, D2->D1): remove every target test email whose hash occurs in the source train or test set; report the count.
- 1.6 For each direction, fit TF-IDF on the SOURCE training set and compute each target test email's maximum cosine similarity to the source training set. Report shares >= 0.90, >= 0.80, < 0.50. Report cross-dataset accuracy on (a) the cleaned target test set and (b) the subset with similarity < 0.90. Generalization claims use (b).

## 2. Features and code
- 2.1 ML: TF-IDF (10,000 features, unigram+bigram) + 4 metadata features scaled to [0,1] = 10,004 dimensions. `vectorizer.pkl` is a dict {'tfidf','scaler','meta_columns'}.
- 2.2 DL: Keras Tokenizer (15,000 words, OOV token), maxlen 400, pre-padding, post-truncation. `vectorizer.pkl` is a dict {'tokenizer','maxlen','num_words','padding','truncating'}.
- 2.3 DL architectures: the agent writes them once per run in the tuning step (`auto_DL_models.py`, layer-level specification in `tune_dl_prompt.md`). The training step imports that file and must not rewrite it, so the tuned and the trained model are identical. The file's MD5 is stored in the run JSON and a copy is stored in the models folder of the run. Seed-42 models are saved as a whole object (.h5, for the existing evaluation scripts) and as a state_dict (_state.pt). `.gitattributes` forces LF line endings so hashes do not depend on the operating system.
- 2.6 Specification gaps closed (clarifications of the same architectures, not new ones): BiLSTM uses cat(h_n[-2], h_n[-1]); recurrent models use the final hidden state; Hybrid applies ReLU after the convolution (as the thesis description states; the v2 Table V module omitted it); AutoModel takes `num_heads` as an argument (it was hard-coded to 4 although Optuna searched it).
- 2.4 BiLSTM final representation is cat(h_n[-2], h_n[-1]). Recurrent models read the last REAL token (pre-padding).
- 2.5 Every searched hyperparameter must be accepted by the class (e.g. AutoModel needs a `num_heads` argument).

## 3. Classical ML
- 3.1 Models (8): seven tuned in `tune_prompt.md` (LogisticRegression, MultinomialNB, GaussianNB, RandomForestClassifier, LinearSVC, SGDClassifier, auto_model) plus VotingClassifier, an ensemble of LogisticRegression + RandomForestClassifier + calibrated LinearSVC with soft voting. Its members are fixed in advance with their tuned parameters (in v2 the agent chose them, possibly from test results). Every tuned model gets the same Optuna budget.
- 3.2 Optuna: TPESampler(seed=42), HyperbandPruner with per-fold reporting, 25 trials per model, objective = 5-fold stratified CV accuracy on a stratified 20% sample of the training set.
- 3.3 Final fit: best parameters, full training set, once per seed in SEEDS.

## 4. Deep learning
- 4.1 Models (9): TextCNN, LSTM, BiLSTM, GRU, CNN, Hybrid, Stacked LSTM, CNN-LSTM, auto_model. LSTM IS tuned.
- 4.2 Optuna: TPESampler(seed=42), MedianPruner, 15 trials per model, 5 epochs on a stratified 25% subsample (80/20 inner split), objective = validation accuracy, gradient clipping 1.0 for all models, identical search ranges per model family.
- 4.3 Final training: max 10 epochs, early stopping on the validation positions (val_idx) with patience 3, once per seed in SEEDS, gradient clipping 1.0. Save per-epoch train/validation loss and accuracy (history.json) and the stopping epoch for every model and seed.
- 4.4 DistilBERT baseline: same split, validation-based early stopping, seed 42 (and 43-46 if time allows).

## 5. Evaluation (per model, per seed, on the test set)
- 5.1 Accuracy, precision, recall, F1, ROC-AUC, confusion matrix.
- 5.2 Save test predictions and probabilities for every model and seed.
- 5.3 Resource metrics: training time, inference time, peak CPU/RAM, peak VRAM, model size.
- 5.4 Report mean +/- population standard deviation (ddof=0) over the five seeds. Main tables use these.

## 6. Statistics
- 6.1 McNemar (continuity-corrected) for ALL model pairs within a dataset, using the seed-42 models.
- 6.2 Holm correction across all pairs; report raw and corrected p-values.

## 7. Analyses (D1/D2 x ML/DL, same procedure)
- 7.1 ROC curves, confusion matrices, calibration curves.
- 7.2 t-SNE on 1,000 sampled test emails (seeded); state exactly which vectors are used.
- 7.3 SHAP for the best classical tree-based model on 300 test emails, both datasets. Log the reason if SHAP is not computed for a model.
- 7.4 Ablation: TF-IDF only vs TF-IDF + 4 metadata features for the best two classical models.

## 8. Run manifest (manifest.json)
Date, dataset, LLM/agent name and version, git commit, package versions, hardware, seeds, generated scripts with MD5, row counts after each cleaning step, train/validation/test sizes, Optuna best parameters per model, output file list.

## 9. Prohibited
No test-set peeking. No model selection from test results. No skipping a model without logging. No unseeded randomness. No claim in a log or summary that is not backed by a saved output file.
