# SPEC: Phishing email detection, full re-run under one fair and reproducible protocol (v3)

Datasets: D1 = Chakraborty (2023), `Phishing_Email.csv`, 18,650 raw rows (md5 8e5c53e1dc4d28d6a6163148c7959d5b);
D2 = Alam (2024), `phishing_email.csv`, 82,486 raw rows (md5 755efff8c9c0f624a0e8134bd3125775).
Everything below applies identically to D1 and D2 and to classical ML and deep learning (DL).
The prompts in `prompts/` implement these rules. If a rule here and a prompt disagree, the prompt is wrong: fix the prompt.

## 0. Global rules
- 0.1 GLOBAL_SEED = 42. SEEDS = [42, 43, 44, 45, 46].
- 0.2 Every random component has an explicit seed (splits, Optuna sampler, subsampling, sklearn `random_state`, numpy, python `random`, torch incl. `cudnn.deterministic=True`, `cudnn.benchmark=False`). No `random_state=None`.
- 0.3 The test set is never used for any decision (hyperparameters, early stopping, model selection, vectorizer fitting).
- 0.4 The agent writes every script in every run (that is the point of the study). Agent-written scripts, this SPEC, the prompts and a run manifest with the MD5 of every generated file are stored in the run folder. The prompts specify explicitly the details that made v2 runs differ (forward pass, early stopping, seeds, splits). Small differences between the generated code of two runs are accepted and documented, not frozen. Within one run, the five seeds use the same generated script. Prompt revisions made after a run started are documented in section 10 and in the git history of `prompts/`.
- 0.5 A technical failure is re-run with the same seed. A result is never re-run because it looks bad. All results are reported as obtained. The only re-executions beyond technical failures were made for measurement validity (0.6), with the tuned parameters unchanged; the accuracies of both executions are reported in section 10.
- 0.6 Measurement conditions. All timed steps (final training, evaluation, visualization) were executed in the final form on the same laptop in Windows performance mode, plugged in, sleep off, nothing else running. A first pass in energy-saver mode gave bimodal epoch times and non-uniform time differences of up to +/-28% between models, so the timed steps of all four runs were re-executed under the fixed power setting. Training time is reported as total fit time and, for DL, per epoch (`epoch_time_s` in history.json).

## 1. Data
- 1.1 Cleaning (prompts/clean_prompt.md): normalized text (lowercase, whitespace); remove unmappable, empty, conflicting-label and exact-duplicate rows, in that order; counts reported.
- 1.2 Stratified 80/20 split, random_state=42, on the cleaned data; a text hash assertion proves no train/test overlap.
- 1.3 Validation positions: stratified 10% of the training rows (random_state=42), saved as val_idx. Training matrices still contain all training rows.
- 1.4 All fitting (TF-IDF, MinMaxScaler, Tokenizer) uses training rows only.
- 1.5 Cross-dataset (D1->D2, D2->D1): remove every target test email whose hash occurs in the source train or test set; report the count.
- 1.6 For each direction, fit TF-IDF on the SOURCE training set and compute each target test email's maximum cosine similarity to the source training set. Report shares >= 0.90, >= 0.80, < 0.50. Report cross-dataset accuracy on (a) the cleaned target test set and (b) the subset with similarity < 0.90. Generalization claims use (b).
- 1.7 Metadata sensitivity (ML only, DL is text-only). The four metadata columns are computed by agent-written cleaning code and their definitions can differ between runs (e.g. urgency_score: substring count vs word-boundary regex). In D2 the text field carries no URL/HTML/IP signal, so url_count, has_ip and has_html are constant 0. Every ML model is therefore also evaluated on the target with (i) urgency_score and (ii) all four metadata columns replaced by the source-train means (`urgency_neutral`, `meta_neutral` in cross_dataset_results.json). The as-saved result is the primary one.

## 2. Features and code
- 2.1 ML: TF-IDF (10,000 features, unigram+bigram) + 4 metadata features scaled to [0,1] = 10,004 dimensions. `vectorizer.pkl` is a dict {'tfidf','scaler','meta_columns'}.
- 2.2 DL: Keras Tokenizer (15,000 words, OOV token), maxlen 400, pre-padding, post-truncation. `vectorizer.pkl` is a dict {'tokenizer','maxlen','num_words','padding','truncating'}.
- 2.3 DL architectures: the agent writes them once per run in the tuning step (`auto_DL_models.py`, layer-level specification in `tune_dl_prompt.md`). The training step imports that file and must not rewrite it, so the tuned and the trained model are identical. The file's MD5 is stored in the run JSON and a copy is stored in the models folder of the run (the root-level `auto_DL_models.py` is only the module of the latest tuning step). Seed-42 models are saved as a whole object (.h5, for the existing evaluation scripts) and as a state_dict (_state.pt). `.gitattributes` forces LF line endings so hashes do not depend on the operating system.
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
- 4.4 DistilBERT baseline: same split, validation-based early stopping, seed 42 (and 43-46 if time allows). STATUS: not yet run under v3; `distilbert_baseline.py` still points at v2 run folders and must not be used as is.

## 5. Evaluation (per model, per seed, on the test set)
- 5.1 Accuracy, precision, recall, F1, ROC-AUC, confusion matrix.
- 5.2 Save test predictions and probabilities for every model and seed.
- 5.3 Resource metrics: training time (total and, for DL, per epoch), peak VRAM, model size. Host RAM is the resident set size (RSS) of the training process tree (mean and maximum over the fit); Windows private bytes are recorded in the JSON (`avg_ram_private_mb`, `max_ram_private_mb`) but not tabulated because they include CUDA commits. CPU% is reported for classical ML only: DL CPU% depends on thread settings written by the agent. ML models are trained in model-major order (all seeds of one model before the next, sparse models first, GaussianNB and auto_model last) so that no model's RSS contains memory left over from another model.
- 5.4 Report mean +/- population standard deviation (ddof=0) over the five seeds. Main tables use these.

## 6. Statistics
- 6.1 McNemar (continuity-corrected) for ALL model pairs within a dataset, using the seed-42 models.
- 6.2 Holm correction across all pairs; report raw and corrected p-values.

## 7. Analyses (D1/D2 x ML/DL, same procedure)
- 7.1 ROC curves, confusion matrices, calibration curves.
- 7.2 t-SNE on 1,000 sampled test emails (seeded); state exactly which vectors are used.
- 7.3 SHAP on 300 test emails, both datasets: RandomForest (interventional, 100 seeded background rows, time budget 1200 s) and auto_model (tree_path_dependent). Max additivity gap is logged. Log the reason if SHAP is not computed for a model.
- 7.4 Ablation: TF-IDF only vs TF-IDF + 4 metadata features for the best two classical models.

## 8. Run manifest (manifest.json)
Date, dataset, LLM/agent name and version, git commit, package versions, hardware, seeds, generated scripts with MD5, row counts after each cleaning step, train/validation/test sizes, Optuna best parameters per model, output file list.

## 9. Prohibited
No test-set peeking. No model selection from test results. No skipping a model without logging. No unseeded randomness. No claim in a log or summary that is not backed by a saved output file.

## 10. Deviations and clarifications log (documented, not hidden)
- 10.1 Timed steps re-executed in performance mode (0.6). Accuracies between the first and final execution differ by at most 1e-4 (D1-ML 4e-5, D1-DL 1e-5, D2-DL 1e-4, D2-ML 1e-4) although the agent wrote different train/eval scripts and the power mode differed; one GRU stopping epoch changed through GPU non-determinism. Tuning was not repeated.
- 10.2 Train prompts revised after the first passes: `train_dl_prompt.md` (three warm-up iterations and one eval pass per architecture before timing, per-epoch `epoch_time_s`, all resource keys stored per seed), `tune_dl_prompt.md` (constructor signatures aligned with the train prompt), `train_prompt.md` (LOOP ORDER RULE: a seed-major loop let the RSS of the first seed's dense models leak into the RAM column of every light model in D2-ML, e.g. LogisticRegression 330 MB -> 1,866 MB; fixed by model-major order, D1-ML light models were not affected). Revisions: see `git log -- prompts/`.
- 10.3 D1-DL: the resumed training step imported the architecture module of the D2-DL tuning step (root file). The two generated modules were verified functionally identical (same accuracies); both are stored in `run_records/D1_DL/`.
- 10.4 Remaining RAM spread inside single ML models (VotingClassifier 2.1 -> ~3 GB across seeds, D2 auto_model +/-1.1 GB) is within-model and reported as mean +/- std.
- 10.5 `generate_thesis_summary.py` and `compare_ml_dl.py` were rewritten: the v2 versions picked the latest run by name (wrong ML/DL pairs) and copied one run's McNemar file into other run folders (the D2-DL file was overwritten once; restored from `run_records/D2_DL`).
- 10.6 The LLM provider quota tier changed during the study (free tier, later prepaid pay-as-you-go for quota only). Model (`gemini-3.6-flash`), prompts and settings were the same.
