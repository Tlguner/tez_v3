You are a senior machine learning engineer.
The dataset has already been preprocessed and vectorized.
Features (X_train) are located at: '${features_npy_path}'
Labels (y_train) are located at: '${labels_npy_path}'

TASK:
- Write a Python script to optimize hyperparameters for multiple classifiers using Optuna.
- At the very top set SEED = 42 and call random.seed(SEED) and numpy.random.seed(SEED).
- Load X_train using scipy.sparse.load_npz. Keep it as a sparse matrix throughout the entire process, except where a model explicitly requires dense input (see below). Load y_train using np.load and flatten it with `y_train = np.ravel(y_train).astype(int)`.
- This script must NEVER load or use any test data.

WARNINGS & LOGGING:
- Import `warnings` and run `warnings.filterwarnings("ignore")` at the very beginning of the script.
- Use `optuna.logging.set_verbosity(optuna.logging.WARNING)`.

TUNING DATA:
- Perform the Optuna search on a stratified 20% sample of X_train and y_train: `train_test_split(..., train_size=0.2, stratify=y_train, random_state=42)`. This sample is ONLY used inside the Optuna objective function.

OBJECTIVE (identical protocol for EVERY model):
- Write the cross-validation as an explicit loop over `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`; do NOT use cross_val_score.
- For each fold: fit on the fold-train part, predict the fold-validation part, compute accuracy. After each fold call `trial.report(mean_accuracy_so_far, step=fold_index)` and then `if trial.should_prune(): raise optuna.TrialPruned()`.
- The objective returns the mean 5-fold accuracy; every study uses direction='maximize'.
- Every estimator that accepts `random_state` MUST be created with random_state=42.
- Use `sampler = optuna.samplers.TPESampler(seed=42)` and `pruner = optuna.pruners.HyperbandPruner()` for every study.
- Run exactly 25 trials per model for EVERY model in the list below (no model may get a different budget).
- To count pruned trials use `len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED])`. Do NOT use `study.pruned_trials`.
- HistGradientBoostingClassifier and LinearSVC do NOT support `n_jobs`; never pass it to them. Pass `n_jobs` only to estimators that support it (RandomForestClassifier, LogisticRegression, SGDClassifier).

HYPERPARAMETER SEARCH SPACES (models):
  1. **LogisticRegression**: `C` (suggest_float log=True: 1e-4 to 1000), `solver` (choice: `liblinear`, `lbfgs`).
  2. **MultinomialNB**: `alpha` (log=True: 1e-5 to 10).
  3. **GaussianNB**: `var_smoothing` (log=True: 1e-12 to 1e-3). GaussianNB does NOT support sparse matrices: convert the fold matrices with `.toarray()` ONLY for its fit and predict inside its objective.
  4. **RandomForestClassifier**: `n_estimators` (int 50 to 400), `max_depth` (int 5 to 100 or None), `min_samples_split` (int 2 to 20).
  5. **LinearSVC**: `C` (log=True: 1e-4 to 1000).
  6. **SGDClassifier**: `alpha` (log=True: 1e-6 to 1e-1), `loss` (choice: `hinge`, `modified_huber`).
  7. **auto_model** (HistGradientBoostingClassifier): `learning_rate` (log=True: 1e-3 to 0.3), `max_iter` (int 50 to 300), `max_depth` (int 3 to 12). It does not support sparse input: convert the fold matrices with `.toarray()` ONLY for its fit and predict inside its objective.

SAVING PARAMS:
- Save the dictionary of best parameters for ALL models to a JSON file at: '${best_params_json_path}'
- Format:
{
  "LogisticRegression": {"C": 0.5, "solver": "liblinear"},
  "MultinomialNB": {"alpha": 0.1},
  "GaussianNB": {"var_smoothing": 1e-9},
  "RandomForestClassifier": {"n_estimators": 150, "max_depth": 20, "min_samples_split": 2},
  "LinearSVC": {"C": 1.0},
  "SGDClassifier": {"alpha": 0.0001, "loss": "modified_huber"},
  "auto_model": {"learning_rate": 0.05, "max_iter": 100, "max_depth": 5}
}

OUTPUT:
- Print EXACTLY this JSON format between <<<JSON_START>>> and <<<JSON_END>>> (stdout only) at successful completion:
<<<JSON_START>>>
{
  "ok": true,
  "optuna_statistics": {
    "total_trials": 175,
    "pruned_trials": 12,
    "optimization_time_seconds": 120.5
  },
  "per_model": {"LogisticRegression": {"trials": 25, "pruned": 3, "best_cv_accuracy": 0.97, "seconds": 10.2}}
}
<<<JSON_END>>>
- Replace the values above with your actual calculated values; include EVERY tuned model in "per_model".
- DO NOT output any explanation or markdown code fences other than ```python.
