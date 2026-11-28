import warnings
warnings.filterwarnings("ignore")

import random
import time
import json
import os
import numpy as np
import scipy.sparse
import optuna

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

optuna.logging.set_verbosity(optuna.logging.WARNING)

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import MultinomialNB, GaussianNB
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import LinearSVC

# File Paths
x_train_path = 'C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_00-59-52/X_train.npz'
y_train_path = 'C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_00-59-52/y_train.npy'
best_params_path = 'C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_00-59-52/best_params.json'

# Data Loading
X_train = scipy.sparse.load_npz(x_train_path)
y_train = np.load(y_train_path)
y_train = np.ravel(y_train).astype(int)

# Stratified 20% sample for tuning
X_sub, _, y_sub, _ = train_test_split(
    X_train, y_train, train_size=0.2, stratify=y_train, random_state=SEED
)

total_start_time = time.time()
best_params_dict = {}
per_model_stats = {}
total_pruned_trials = 0
total_trials_count = 0

models_to_tune = ["LogisticRegression", "MultinomialNB", "GaussianNB", "RandomForestClassifier", "LinearSVC", "SGDClassifier", "auto_model"]

for model_name in models_to_tune:
    start_time_model = time.time()
    
    def objective(trial):
        # Instantiate Classifier based on model_name
        if model_name == "LogisticRegression":
            C = trial.suggest_float("C", 1e-4, 10, log=True)
            solver = trial.suggest_categorical("solver", ["liblinear", "lbfgs"])
            clf = LogisticRegression(C=C, solver=solver, random_state=SEED, n_jobs=-1 if solver != "liblinear" else 1)
            requires_dense = False
        
        elif model_name == "MultinomialNB":
            alpha = trial.suggest_float("alpha", 1e-3, 10, log=True)
            clf = MultinomialNB(alpha=alpha)
            requires_dense = False
        
        elif model_name == "GaussianNB":
            var_smoothing = trial.suggest_float("var_smoothing", 1e-12, 1e-6, log=True)
            clf = GaussianNB(var_smoothing=var_smoothing)
            requires_dense = True
        
        elif model_name == "RandomForestClassifier":
            n_estimators = trial.suggest_int("n_estimators", 50, 200)
            max_depth_choice = trial.suggest_categorical("max_depth", [None] + list(range(5, 31)))
            min_samples_split = trial.suggest_int("min_samples_split", 2, 10)
            clf = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth_choice,
                min_samples_split=min_samples_split,
                random_state=SEED,
                n_jobs=-1
            )
            requires_dense = False
        
        elif model_name == "LinearSVC":
            C = trial.suggest_float("C", 1e-4, 10, log=True)
            clf = LinearSVC(C=C, random_state=SEED)
            requires_dense = False
        
        elif model_name == "SGDClassifier":
            alpha = trial.suggest_float("alpha", 1e-6, 1e-1, log=True)
            loss = trial.suggest_categorical("loss", ["hinge", "modified_huber"])
            clf = SGDClassifier(alpha=alpha, loss=loss, random_state=SEED, n_jobs=-1)
            requires_dense = False
        
        elif model_name == "auto_model":
            learning_rate = trial.suggest_float("learning_rate", 1e-3, 1e-1, log=True)
            max_iter = trial.suggest_int("max_iter", 50, 150)
            max_depth = trial.suggest_int("max_depth", 3, 8)
            clf = HistGradientBoostingClassifier(
                learning_rate=learning_rate,
                max_iter=max_iter,
                max_depth=max_depth,
                random_state=SEED
            )
            requires_dense = True

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        fold_accuracies = []

        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_sub, y_sub)):
            X_train_fold, X_val_fold = X_sub[train_idx], X_sub[val_idx]
            y_train_fold, y_val_fold = y_sub[train_idx], y_sub[val_idx]

            if requires_dense:
                X_train_fold_in = X_train_fold.toarray()
                X_val_fold_in = X_val_fold.toarray()
            else:
                X_train_fold_in = X_train_fold
                X_val_fold_in = X_val_fold

            clf.fit(X_train_fold_in, y_train_fold)
            preds = clf.predict(X_val_fold_in)
            acc = accuracy_score(y_val_fold, preds)
            fold_accuracies.append(acc)

            mean_acc_so_far = float(np.mean(fold_accuracies))
            trial.report(mean_acc_so_far, step=fold_idx)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return float(np.mean(fold_accuracies))

    sampler = optuna.samplers.TPESampler(seed=SEED)
    pruner = optuna.pruners.HyperbandPruner()
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)
    study.optimize(objective, n_trials=25)

    elapsed_time = round(time.time() - start_time_model, 2)
    pruned_count = len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED])
    
    best_params_dict[model_name] = study.best_params
    per_model_stats[model_name] = {
        "trials": 25,
        "pruned": pruned_count,
        "best_cv_accuracy": round(study.best_value, 4),
        "seconds": elapsed_time
    }
    
    total_pruned_trials += pruned_count
    total_trials_count += 25

# Save best parameters to JSON
os.makedirs(os.path.dirname(best_params_path), exist_ok=True)
with open(best_params_path, 'w') as f:
    json.dump(best_params_dict, f, indent=2)

total_optimization_time = round(time.time() - total_start_time, 2)

output_data = {
    "ok": True,
    "optuna_statistics": {
        "total_trials": total_trials_count,
        "pruned_trials": total_pruned_trials,
        "optimization_time_seconds": total_optimization_time
    },
    "per_model": per_model_stats
}

print("<<<JSON_START>>>")
print(json.dumps(output_data, indent=2))
print("<<<JSON_END>>>")
