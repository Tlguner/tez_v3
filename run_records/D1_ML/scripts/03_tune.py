import warnings
warnings.filterwarnings("ignore")

import random
import numpy as np
import scipy.sparse
import json
import time
import os
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import MultinomialNB, GaussianNB
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import LinearSVC
import optuna

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

optuna.logging.set_verbosity(optuna.logging.WARNING)

# File paths
X_TRAIN_PATH = 'C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_18-42-28/X_train.npz'
Y_TRAIN_PATH = 'C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_18-42-28/y_train.npy'
BEST_PARAMS_PATH = 'C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_18-42-28/best_params.json'

# Load data
X_train = scipy.sparse.load_npz(X_TRAIN_PATH)
y_train = np.load(Y_TRAIN_PATH)
y_train = np.ravel(y_train).astype(int)

# 20% Stratified Sample for Hyperparameter Tuning
X_sub, _, y_sub, _ = train_test_split(
    X_train, y_train, train_size=0.2, stratify=y_train, random_state=SEED
)

total_start_time = time.time()
best_params_all = {}
per_model_stats = {}
total_pruned_trials = 0
total_trials_count = 0

model_names = [
    "LogisticRegression",
    "MultinomialNB",
    "GaussianNB",
    "RandomForestClassifier",
    "LinearSVC",
    "SGDClassifier",
    "auto_model"
]

def create_objective(model_name):
    def objective(trial):
        # Instantiate model based on hyperparameter choices
        if model_name == "LogisticRegression":
            c_val = trial.suggest_float("C", 1e-4, 1000.0, log=True)
            solver_val = trial.suggest_categorical("solver", ["liblinear", "lbfgs"])
            clf = LogisticRegression(C=c_val, solver=solver_val, random_state=SEED, n_jobs=-1)
            requires_dense = False

        elif model_name == "MultinomialNB":
            alpha_val = trial.suggest_float("alpha", 1e-5, 10.0, log=True)
            clf = MultinomialNB(alpha=alpha_val)
            requires_dense = False

        elif model_name == "GaussianNB":
            var_smoothing_val = trial.suggest_float("var_smoothing", 1e-12, 1.0, log=True)
            clf = GaussianNB(var_smoothing=var_smoothing_val)
            requires_dense = True

        elif model_name == "RandomForestClassifier":
            n_estimators_val = trial.suggest_int("n_estimators", 50, 400)
            max_depth_val = trial.suggest_categorical("max_depth", [None] + list(range(5, 101)))
            min_samples_split_val = trial.suggest_int("min_samples_split", 2, 20)
            clf = RandomForestClassifier(
                n_estimators=n_estimators_val,
                max_depth=max_depth_val,
                min_samples_split=min_samples_split_val,
                random_state=SEED,
                n_jobs=-1
            )
            requires_dense = False

        elif model_name == "LinearSVC":
            c_val = trial.suggest_float("C", 1e-4, 1000.0, log=True)
            clf = LinearSVC(C=c_val, random_state=SEED)
            requires_dense = False

        elif model_name == "SGDClassifier":
            alpha_val = trial.suggest_float("alpha", 1e-6, 1e-1, log=True)
            loss_val = trial.suggest_categorical("loss", ["hinge", "modified_huber"])
            clf = SGDClassifier(alpha=alpha_val, loss=loss_val, random_state=SEED, n_jobs=-1)
            requires_dense = False

        elif model_name == "auto_model":
            learning_rate_val = trial.suggest_float("learning_rate", 1e-3, 0.3, log=True)
            max_iter_val = trial.suggest_int("max_iter", 50, 300)
            max_depth_val = trial.suggest_int("max_depth", 3, 12)
            clf = HistGradientBoostingClassifier(
                learning_rate=learning_rate_val,
                max_iter=max_iter_val,
                max_depth=max_depth_val,
                random_state=SEED
            )
            requires_dense = True

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        fold_accuracies = []

        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_sub, y_sub)):
            X_fold_train, X_fold_val = X_sub[train_idx], X_sub[val_idx]
            y_fold_train, y_fold_val = y_sub[train_idx], y_sub[val_idx]

            if requires_dense:
                X_fold_train_in = X_fold_train.toarray()
                X_fold_val_in = X_fold_val.toarray()
            else:
                X_fold_train_in = X_fold_train
                X_fold_val_in = X_fold_val

            clf.fit(X_fold_train_in, y_fold_train)
            preds = clf.predict(X_fold_val_in)
            acc = accuracy_score(y_fold_val, preds)
            fold_accuracies.append(acc)

            mean_accuracy_so_far = float(np.mean(fold_accuracies))
            trial.report(mean_accuracy_so_far, step=fold_idx)

            if trial.should_prune():
                raise optuna.TrialPruned()

        return float(np.mean(fold_accuracies))

    return objective

for m_name in model_names:
    model_start_time = time.time()
    sampler = optuna.samplers.TPESampler(seed=SEED)
    pruner = optuna.pruners.HyperbandPruner()
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)
    
    study.optimize(create_objective(m_name), n_trials=25)
    
    elapsed_time = round(time.time() - model_start_time, 2)
    pruned_count = len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED])
    
    total_pruned_trials += pruned_count
    total_trials_count += len(study.trials)
    
    best_params_all[m_name] = study.best_params
    per_model_stats[m_name] = {
        "trials": len(study.trials),
        "pruned": pruned_count,
        "best_cv_accuracy": round(study.best_value, 4),
        "seconds": elapsed_time
    }

total_opt_time = round(time.time() - total_start_time, 2)

# Save best parameters to JSON file
os.makedirs(os.path.dirname(BEST_PARAMS_PATH), exist_ok=True)
with open(BEST_PARAMS_PATH, 'w', encoding='utf-8') as f:
    json.dump(best_params_all, f, indent=2)

# Prepare output payload
output_payload = {
    "ok": True,
    "optuna_statistics": {
        "total_trials": total_trials_count,
        "pruned_trials": total_pruned_trials,
        "optimization_time_seconds": total_opt_time
    },
    "per_model": per_model_stats
}

print("<<<JSON_START>>>")
print(json.dumps(output_payload, indent=2))
print("<<<JSON_END>>>")
