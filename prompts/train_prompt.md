You are a senior machine learning engineer.
The dataset has already been preprocessed and vectorized.
Features are located at:
- Train: '${features_npy_path}'
- Test: '${test_features_path}'
Labels are located at:
- Train: '${labels_npy_path}'
- Test: '${test_labels_path}'
Vectorizer is saved at: '${vectorizer_pkl_path}'
Best hyperparameters are saved as a JSON file at: '${best_params_json_path}'

TASK:
- Write a Python script that trains 8 classifiers with the pre-tuned hyperparameters, once for EACH seed in SEEDS = [42, 43, 44, 45, 46], using the model-major loop order defined in LOOP ORDER RULE below.
- Load the sparse features with `scipy.sparse.load_npz` and keep them sparse (see the dense exceptions below). Load labels with `np.load`, then `np.ravel(...).astype(int)`.
- Import `warnings` and run `warnings.filterwarnings("ignore")` at the very beginning of the script.
- The test set is used ONLY to compute the final metrics and predictions. It must not influence any choice (parameters, ensemble members, thresholds).

LOADING HYPERPARAMETERS:
- Load '${best_params_json_path}' with the `json` module. It must contain `LogisticRegression`, `MultinomialNB`, `GaussianNB`, `RandomForestClassifier`, `LinearSVC`, `SGDClassifier`, `auto_model`.
- If the file or any of these keys is missing, STOP with an error. Do NOT fall back to defaults.

REPRODUCIBILITY:
- For every (model, seed) fit with seed s: call random.seed(s) and numpy.random.seed(s), and create every estimator that accepts `random_state` with random_state=s.

MODELS (8), trained on the FULL training set with the loaded parameters:
  1. LogisticRegression (C, solver)
  2. MultinomialNB (alpha)
  3. GaussianNB (var_smoothing). It does NOT support sparse input: convert with `.toarray()` ONLY for its fit and predict steps.
  4. RandomForestClassifier (n_estimators, max_depth, min_samples_split)
  5. LinearSVC (C)
  6. SGDClassifier (alpha, loss)
  7. VotingClassifier (hybrid ensemble). Import exactly: `from sklearn.calibration import CalibratedClassifierCV` (the module is `sklearn.calibration`, NOT `sklearn.calibrated`) and `from sklearn.ensemble import VotingClassifier, RandomForestClassifier, HistGradientBoostingClassifier`. Its members are FIXED in advance and must not be chosen from results: soft voting over LogisticRegression, RandomForestClassifier and `CalibratedClassifierCV(LinearSVC(...), method='sigmoid', cv=3)`, each with its own tuned parameters. Name the members in the description as "LogisticRegression + RandomForestClassifier + LinearSVC".
  8. auto_model (HistGradientBoostingClassifier: learning_rate, max_iter, max_depth). It does NOT support sparse input: convert with `.toarray()` ONLY for its fit and predict steps.
- MEMORY RULE (the v3 D2 run violated it): the matrices stay sparse everywhere. NEVER create a module-level or shared dense matrix (no `X_train_dense = X_train.toarray()` at the top of the script). For GaussianNB and auto_model only, create the dense copy INSIDE the function that trains that one model, use it for fit and predict, then `del` it before the next model starts. The ResourceMonitor of every other model must therefore see only sparse data.
- LOOP ORDER RULE (resource measurement validity; the v3 D2 run violated it, RSS of light models rose from 330 MB to 1.9 GB after the first seed's dense models): use MODEL-MAJOR order, `for m_name in ORDER: for seed in SEEDS:`. NEVER nest `for seed` outside `for model`. ORDER is fixed: LogisticRegression, MultinomialNB, RandomForestClassifier, LinearSVC, SGDClassifier, VotingClassifier, GaussianNB, auto_model (all sparse models first, dense models last; no `.toarray()` may run before GaussianNB). After EVERY (model, seed) fit, once predictions and metrics are computed and the seed-42 model has been saved with joblib, `del` the model, `pred`, `proba` and any dense copies, then call `gc.collect()`. The reported RAM of a model must not contain memory left over from another model.
- `n_jobs`: never pass it to HistGradientBoostingClassifier, LinearSVC, MultinomialNB, GaussianNB. Pass it only to RandomForestClassifier, LogisticRegression, SGDClassifier, VotingClassifier.
- SGDClassifier needs predict_proba only if it is used in a soft vote; it is not a member here.

RESOURCE MONITORING (MANDATORY):
- `from resource_monitor import ResourceMonitor`. For EVERY (model, seed) fit: `monitor = ResourceMonitor()`, `monitor.start()` before fitting, `metrics = monitor.stop()` after fitting (stop() returns the dictionary; do NOT call get_metrics()). Measure `time_s` of the fit. `ResourceMonitor.stop()` does NOT return the elapsed time: measure `time_s` yourself with `t0 = time.perf_counter()` right before the fit/training and `time_s = round(time.perf_counter() - t0, 4)` right after it (fit/training only, not prediction). Never write 0.0 as a placeholder; `time_s` must be the real measured value. Fast models can finish before the monitor takes its first sample; that is acceptable, do not fake CPU/RAM values.

PER (MODEL, SEED) OUTPUTS:
- Predict on the test set: `pred = model.predict(X_test)` and the positive-class score `proba` (predict_proba[:, 1]; for LinearSVC and SGDClassifier without predict_proba use decision_function). Compute accuracy, precision, recall, f1 (average='binary').
- Let run_dir = os.path.dirname('${models_dir}'). Save `pred` (int8) and `proba` (float32) to `run_dir/predictions/<ModelName>_seed<seed>.npz` (create the directory).
- Only for seed 42: save the fitted model with `joblib.dump(model, '${models_dir}/<ModelName>.pkl')` (create '${models_dir}' if missing).
- Write ALL per-seed metrics, plus mean and population standard deviation (numpy std, ddof=0) over the five seeds, to `run_dir/seed_results.json`. The file must have EXACTLY this structure: `{"seeds": [42, 43, 44, 45, 46], "models": {"<model_name>": [{"seed": 42, "accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "time_s": 0.0}, ...one entry per seed...]}, "metrics_mean_std": {"<model_name>": {"accuracy": [mean, std], "precision": [mean, std], "recall": [mean, std], "f1": [mean, std], "time_s": [mean, std]}}}` (other measured keys such as CPU/RAM/VRAM may be added inside the same dictionaries).

OUTPUT:
- At successful end print EXACTLY this JSON between <<<JSON_START>>> and <<<JSON_END>>> (stdout only). "metrics" holds the seed-42 values (other scripts read it); "metrics_mean_std" holds mean and std over the five seeds. "best_model" is the model with the highest mean test F1 over the five seeds (descriptive only; it is not used for any selection).
- "model_descriptions" must be dynamic strings that state the actual parameters used. For VotingClassifier list all members with their parameters. For auto_model state the architecture, its parameters, and 1-2 sentences on why a gradient-boosting model suits high-dimensional TF-IDF features.
<<<JSON_START>>>
{
  "ok": true,
  "seeds": [42, 43, 44, 45, 46],
  "models_trained": ["LogisticRegression", "MultinomialNB", "GaussianNB", "RandomForestClassifier", "LinearSVC", "SGDClassifier", "VotingClassifier", "auto_model"],
  "best_model": "LinearSVC",
  "model_descriptions": {"LogisticRegression": "L2 Logistic Regression with C=7.0, solver=liblinear, tuned with Optuna"},
  "metrics": {
    "LogisticRegression": {"accuracy": 0.95, "precision": 0.94, "recall": 0.95, "f1": 0.945, "time_s": 4.5, "avg_cpu_percent": 8.2, "max_cpu_percent": 15.5, "avg_ram_mb": 45.3, "max_ram_mb": 50.1}
  },
  "metrics_mean_std": {
    "LogisticRegression": {"accuracy": [0.95, 0.001], "f1": [0.945, 0.001], "time_s": [4.6, 0.2]}
  }
}
<<<JSON_END>>>
- Include EVERY model in "model_descriptions", "metrics" and "metrics_mean_std"; replace the example values with the real ones.
- DO NOT output any explanation or markdown code fences other than ```python.
