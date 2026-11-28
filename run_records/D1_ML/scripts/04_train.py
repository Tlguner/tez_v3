import warnings
warnings.filterwarnings("ignore")

import os
import sys
import json
import time
import random
import gc
import numpy as np
import scipy.sparse as sp
import joblib

from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import MultinomialNB, GaussianNB
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, VotingClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from resource_monitor import ResourceMonitor

SEEDS = [42, 43, 44, 45, 46]
RUN_DIR = "C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_18-42-28"

X_TRAIN_PATH = os.path.join(RUN_DIR, "X_train.npz")
X_TEST_PATH = os.path.join(RUN_DIR, "X_test.npz")
Y_TRAIN_PATH = os.path.join(RUN_DIR, "y_train.npy")
Y_TEST_PATH = os.path.join(RUN_DIR, "y_test.npy")
BEST_PARAMS_PATH = os.path.join(RUN_DIR, "best_params.json")

PREDICTIONS_DIR = os.path.join(RUN_DIR, "predictions")
MODELS_DIR = os.path.join(RUN_DIR, "models")

os.makedirs(PREDICTIONS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# 1. Load Hyperparameters
REQUIRED_KEYS = [
    "LogisticRegression", "MultinomialNB", "GaussianNB",
    "RandomForestClassifier", "LinearSVC", "SGDClassifier", "auto_model"
]

if not os.path.exists(BEST_PARAMS_PATH):
    raise FileNotFoundError(f"Best parameters file not found at: {BEST_PARAMS_PATH}")

with open(BEST_PARAMS_PATH, "r", encoding="utf-8") as f:
    best_params = json.load(f)

for key in REQUIRED_KEYS:
    if key not in best_params:
        raise KeyError(f"Missing required hyperparameter key '{key}' in {BEST_PARAMS_PATH}")

# 2. Load Features and Labels
X_train = sp.load_npz(X_TRAIN_PATH)
X_test = sp.load_npz(X_TEST_PATH)
y_train = np.ravel(np.load(Y_TRAIN_PATH)).astype(int)
y_test = np.ravel(np.load(Y_TEST_PATH)).astype(int)

MODELS = [
    "LogisticRegression",
    "MultinomialNB",
    "GaussianNB",
    "RandomForestClassifier",
    "LinearSVC",
    "SGDClassifier",
    "VotingClassifier",
    "auto_model"
]

all_seed_results = {m: [] for m in MODELS}
seed_42_metrics = {}

for model_name in MODELS:
    for seed in SEEDS:
        random.seed(seed)
        np.random.seed(seed)

        is_dense = model_name in ["GaussianNB", "auto_model"]
        if is_dense:
            X_tr = X_train.toarray()
            X_te = X_test.toarray()
        else:
            X_tr = X_train
            X_te = X_test

        if model_name == "LogisticRegression":
            clf = LogisticRegression(**best_params["LogisticRegression"], random_state=seed, n_jobs=-1)
        elif model_name == "MultinomialNB":
            clf = MultinomialNB(**best_params["MultinomialNB"])
        elif model_name == "GaussianNB":
            clf = GaussianNB(**best_params["GaussianNB"])
        elif model_name == "RandomForestClassifier":
            clf = RandomForestClassifier(**best_params["RandomForestClassifier"], random_state=seed, n_jobs=-1)
        elif model_name == "LinearSVC":
            clf = LinearSVC(**best_params["LinearSVC"], random_state=seed)
        elif model_name == "SGDClassifier":
            clf = SGDClassifier(**best_params["SGDClassifier"], random_state=seed, n_jobs=-1)
        elif model_name == "VotingClassifier":
            lr_member = LogisticRegression(**best_params["LogisticRegression"], random_state=seed, n_jobs=-1)
            rf_member = RandomForestClassifier(**best_params["RandomForestClassifier"], random_state=seed, n_jobs=-1)
            svc_member = LinearSVC(**best_params["LinearSVC"], random_state=seed)
            cal_svc = CalibratedClassifierCV(svc_member, method='sigmoid', cv=3)
            clf = VotingClassifier(
                estimators=[
                    ('lr', lr_member),
                    ('rf', rf_member),
                    ('svc', cal_svc)
                ],
                voting='soft',
                n_jobs=-1
            )
        elif model_name == "auto_model":
            clf = HistGradientBoostingClassifier(**best_params["auto_model"], random_state=seed)
        else:
            raise ValueError(f"Unknown model name: {model_name}")

        monitor = ResourceMonitor()
        monitor.start()
        t0 = time.perf_counter()
        clf.fit(X_tr, y_train)
        time_s = round(time.perf_counter() - t0, 4)
        resource_metrics = monitor.stop()

        pred = clf.predict(X_te)

        if hasattr(clf, "predict_proba"):
            proba = clf.predict_proba(X_te)[:, 1]
        elif hasattr(clf, "decision_function"):
            proba = clf.decision_function(X_te)
        else:
            proba = pred.astype(np.float32)

        if is_dense:
            del X_tr, X_te
            gc.collect()

        pred_int8 = pred.astype(np.int8)
        proba_float32 = proba.astype(np.float32)

        acc = float(accuracy_score(y_test, pred))
        prec = float(precision_score(y_test, pred, average='binary', zero_division=0))
        rec = float(recall_score(y_test, pred, average='binary', zero_division=0))
        f1 = float(f1_score(y_test, pred, average='binary', zero_division=0))

        pred_path = os.path.join(PREDICTIONS_DIR, f"{model_name}_seed{seed}.npz")
        np.savez_compressed(pred_path, pred=pred_int8, proba=proba_float32)

        if seed == 42:
            model_path = os.path.join(MODELS_DIR, f"{model_name}.pkl")
            joblib.dump(clf, model_path)

        rec_dict = {
            "seed": seed,
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "time_s": time_s
        }
        if isinstance(resource_metrics, dict):
            for k, v in resource_metrics.items():
                if isinstance(v, (int, float)):
                    rec_dict[k] = round(v, 4)
                else:
                    rec_dict[k] = v

        all_seed_results[model_name].append(rec_dict)

        if seed == 42:
            seed_42_metrics[model_name] = rec_dict

metrics_mean_std = {}
for model_name, records in all_seed_results.items():
    metrics_mean_std[model_name] = {}
    metric_keys = [k for k in records[0].keys() if k != "seed"]
    for k in metric_keys:
        vals = [r[k] for r in records if k in r and isinstance(r[k], (int, float))]
        if vals:
            mean_val = float(np.mean(vals))
            std_val = float(np.std(vals, ddof=0))
            metrics_mean_std[model_name][k] = [round(mean_val, 4), round(std_val, 4)]

best_model = max(
    MODELS,
    key=lambda m: metrics_mean_std[m]["f1"][0]
)

seed_results_data = {
    "seeds": SEEDS,
    "models": all_seed_results,
    "metrics_mean_std": metrics_mean_std
}

seed_results_file = os.path.join(RUN_DIR, "seed_results.json")
with open(seed_results_file, "w", encoding="utf-8") as f:
    json.dump(seed_results_data, f, indent=2)

def fmt_p(p_dict):
    return ", ".join(f"{k}={v}" for k, v in p_dict.items())

model_descriptions = {
    "LogisticRegression": f"LogisticRegression with parameters: {fmt_p(best_params['LogisticRegression'])}.",
    "MultinomialNB": f"MultinomialNB with parameters: {fmt_p(best_params['MultinomialNB'])}.",
    "GaussianNB": f"GaussianNB with parameters: {fmt_p(best_params['GaussianNB'])}.",
    "RandomForestClassifier": f"RandomForestClassifier with parameters: {fmt_p(best_params['RandomForestClassifier'])}.",
    "LinearSVC": f"LinearSVC with parameters: {fmt_p(best_params['LinearSVC'])}.",
    "SGDClassifier": f"SGDClassifier with parameters: {fmt_p(best_params['SGDClassifier'])}.",
    "VotingClassifier": (
        f"VotingClassifier soft voting ensemble over members LogisticRegression + RandomForestClassifier + LinearSVC: "
        f"LogisticRegression({fmt_p(best_params['LogisticRegression'])}), "
        f"RandomForestClassifier({fmt_p(best_params['RandomForestClassifier'])}), and "
        f"CalibratedClassifierCV(LinearSVC({fmt_p(best_params['LinearSVC'])}), method='sigmoid', cv=3)."
    ),
    "auto_model": (
        f"HistGradientBoostingClassifier architecture with parameters: {fmt_p(best_params['auto_model'])}. "
        f"Histogram-based binning partitions features efficiently into discrete intervals, allowing fast non-linear decision boundary modeling "
        f"and strong feature-interaction capture across high-dimensional TF-IDF vectors."
    )
}

stdout_output = {
    "ok": True,
    "seeds": SEEDS,
    "models_trained": MODELS,
    "best_model": best_model,
    "model_descriptions": model_descriptions,
    "metrics": seed_42_metrics,
    "metrics_mean_std": metrics_mean_std
}

print("<<<JSON_START>>>")
print(json.dumps(stdout_output, indent=2))
print("<<<JSON_END>>>")
