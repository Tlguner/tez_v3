import warnings
warnings.filterwarnings("ignore")

import os
import sys
import json
import time
import random
import joblib
import numpy as np
import scipy.sparse as sp

from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import MultinomialNB, GaussianNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, VotingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from resource_monitor import ResourceMonitor

SEEDS = [42, 43, 44, 45, 46]
MODEL_NAMES = [
    "LogisticRegression",
    "MultinomialNB",
    "GaussianNB",
    "RandomForestClassifier",
    "LinearSVC",
    "SGDClassifier",
    "VotingClassifier",
    "auto_model"
]

BASE_DIR = r"C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_00-59-52"
TRAIN_X_PATH = os.path.join(BASE_DIR, "X_train.npz")
TEST_X_PATH = os.path.join(BASE_DIR, "X_test.npz")
TRAIN_Y_PATH = os.path.join(BASE_DIR, "y_train.npy")
TEST_Y_PATH = os.path.join(BASE_DIR, "y_test.npy")
VECTORIZER_PATH = os.path.join(BASE_DIR, "vectorizer.pkl")
BEST_PARAMS_PATH = os.path.join(BASE_DIR, "best_params.json")

MODELS_DIR = os.path.join(BASE_DIR, "models")
PREDICTIONS_DIR = os.path.join(BASE_DIR, "predictions")
SEED_RESULTS_PATH = os.path.join(BASE_DIR, "seed_results.json")


def load_hyperparameters(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Best hyperparameters file not found at: {path}")
    with open(path, "r", encoding="utf-8") as f:
        params = json.load(f)
    
    required_keys = [
        "LogisticRegression",
        "MultinomialNB",
        "GaussianNB",
        "RandomForestClassifier",
        "LinearSVC",
        "SGDClassifier",
        "auto_model"
    ]
    for key in required_keys:
        if key not in params:
            raise ValueError(f"Missing required hyperparameter key '{key}' in {path}")
    return params


def create_model_instance(name, params, seed):
    if name == "LogisticRegression":
        p = params["LogisticRegression"].copy()
        p.update({"random_state": seed, "n_jobs": -1})
        return LogisticRegression(**p)

    elif name == "MultinomialNB":
        p = params["MultinomialNB"].copy()
        return MultinomialNB(**p)

    elif name == "GaussianNB":
        p = params["GaussianNB"].copy()
        return GaussianNB(**p)

    elif name == "RandomForestClassifier":
        p = params["RandomForestClassifier"].copy()
        p.update({"random_state": seed, "n_jobs": -1})
        return RandomForestClassifier(**p)

    elif name == "LinearSVC":
        p = params["LinearSVC"].copy()
        p.update({"random_state": seed})
        return LinearSVC(**p)

    elif name == "SGDClassifier":
        p = params["SGDClassifier"].copy()
        p.update({"random_state": seed, "n_jobs": -1})
        return SGDClassifier(**p)

    elif name == "VotingClassifier":
        lr_p = params["LogisticRegression"].copy()
        lr_p.update({"random_state": seed, "n_jobs": -1})
        lr_est = LogisticRegression(**lr_p)

        rf_p = params["RandomForestClassifier"].copy()
        rf_p.update({"random_state": seed, "n_jobs": -1})
        rf_est = RandomForestClassifier(**rf_p)

        svc_p = params["LinearSVC"].copy()
        svc_p.update({"random_state": seed})
        svc_base = LinearSVC(**svc_p)
        svc_calibrated = CalibratedClassifierCV(estimator=svc_base, method="sigmoid", cv=3)

        estimators = [
            ("lr", lr_est),
            ("rf", rf_est),
            ("svc", svc_calibrated)
        ]
        return VotingClassifier(estimators=estimators, voting="soft", n_jobs=-1)

    elif name == "auto_model":
        p = params["auto_model"].copy()
        p.update({"random_state": seed})
        return HistGradientBoostingClassifier(**p)

    else:
        raise ValueError(f"Unknown model name: {name}")


def generate_descriptions(params):
    descriptions = {}
    descriptions["LogisticRegression"] = (
        f"LogisticRegression with tuned parameters: {params['LogisticRegression']}"
    )
    descriptions["MultinomialNB"] = (
        f"MultinomialNB with tuned parameters: {params['MultinomialNB']}"
    )
    descriptions["GaussianNB"] = (
        f"GaussianNB with tuned parameters: {params['GaussianNB']}"
    )
    descriptions["RandomForestClassifier"] = (
        f"RandomForestClassifier with tuned parameters: {params['RandomForestClassifier']}"
    )
    descriptions["LinearSVC"] = (
        f"LinearSVC with tuned parameters: {params['LinearSVC']}"
    )
    descriptions["SGDClassifier"] = (
        f"SGDClassifier with tuned parameters: {params['SGDClassifier']}"
    )
    descriptions["VotingClassifier"] = (
        "Soft VotingClassifier ensemble of LogisticRegression + RandomForestClassifier + LinearSVC. "
        f"Members: LogisticRegression({params['LogisticRegression']}), "
        f"RandomForestClassifier({params['RandomForestClassifier']}), "
        f"CalibratedClassifierCV(LinearSVC({params['LinearSVC']}), method='sigmoid', cv=3)."
    )
    descriptions["auto_model"] = (
        f"HistGradientBoostingClassifier (auto_model) with parameters: {params['auto_model']}. "
        "HistGradientBoostingClassifier provides non-linear tree-based gradient boosting capability. "
        "When applied to dense representations derived from high-dimensional TF-IDF features, it effectively captures complex interactions between terms."
    )
    return descriptions


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(PREDICTIONS_DIR, exist_ok=True)

    params = load_hyperparameters(BEST_PARAMS_PATH)

    X_train_sparse = sp.load_npz(TRAIN_X_PATH)
    X_test_sparse = sp.load_npz(TEST_X_PATH)
    y_train = np.ravel(np.load(TRAIN_Y_PATH)).astype(int)
    y_test = np.ravel(np.load(TEST_Y_PATH)).astype(int)

    all_seed_results = {model_name: [] for model_name in MODEL_NAMES}

    for seed in SEEDS:
        for model_name in MODEL_NAMES:
            random.seed(seed)
            np.random.seed(seed)

            model = create_model_instance(model_name, params, seed)

            requires_dense = model_name in ["GaussianNB", "auto_model"]
            if requires_dense:
                X_tr = X_train_sparse.toarray()
                X_te = X_test_sparse.toarray()
            else:
                X_tr = X_train_sparse
                X_te = X_test_sparse

            monitor = ResourceMonitor()
            monitor.start()
            t0 = time.perf_counter()
            model.fit(X_tr, y_train)
            time_s = round(time.perf_counter() - t0, 4)
            res_metrics = monitor.stop()

            pred = model.predict(X_te).astype(np.int8)

            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(X_te)[:, 1].astype(np.float32)
            elif hasattr(model, "decision_function"):
                proba = model.decision_function(X_te).astype(np.float32)
            else:
                proba = pred.astype(np.float32)

            acc = float(accuracy_score(y_test, pred))
            prec = float(precision_score(y_test, pred, average="binary", zero_division=0))
            rec = float(recall_score(y_test, pred, average="binary", zero_division=0))
            f1 = float(f1_score(y_test, pred, average="binary", zero_division=0))

            pred_save_path = os.path.join(PREDICTIONS_DIR, f"{model_name}_seed{seed}.npz")
            np.savez_compressed(pred_save_path, pred=pred, proba=proba)

            if seed == 42:
                model_save_path = os.path.join(MODELS_DIR, f"{model_name}.pkl")
                joblib.dump(model, model_save_path)

            run_entry = {
                "seed": seed,
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "time_s": time_s,
                "avg_cpu_percent": round(res_metrics.get("avg_cpu_percent", 0.0), 2),
                "max_cpu_percent": round(res_metrics.get("max_cpu_percent", 0.0), 2),
                "avg_ram_mb": round(res_metrics.get("avg_ram_mb", 0.0), 2),
                "max_ram_mb": round(res_metrics.get("max_ram_mb", 0.0), 2)
            }

            all_seed_results[model_name].append(run_entry)

    metrics_seed42 = {}
    metrics_mean_std = {}

    best_model_name = None
    best_mean_f1 = -1.0

    for model_name in MODEL_NAMES:
        runs = all_seed_results[model_name]
        seed42_run = next(r for r in runs if r["seed"] == 42)
        metrics_seed42[model_name] = {
            "accuracy": seed42_run["accuracy"],
            "precision": seed42_run["precision"],
            "recall": seed42_run["recall"],
            "f1": seed42_run["f1"],
            "time_s": seed42_run["time_s"],
            "avg_cpu_percent": seed42_run["avg_cpu_percent"],
            "max_cpu_percent": seed42_run["max_cpu_percent"],
            "avg_ram_mb": seed42_run["avg_ram_mb"],
            "max_ram_mb": seed42_run["max_ram_mb"]
        }

        metric_keys = ["accuracy", "precision", "recall", "f1", "time_s", "avg_cpu_percent", "max_cpu_percent", "avg_ram_mb", "max_ram_mb"]
        ms_dict = {}
        for key in metric_keys:
            vals = [r[key] for r in runs]
            mean_val = float(np.mean(vals))
            std_val = float(np.std(vals, ddof=0))
            ms_dict[key] = [round(mean_val, 4), round(std_val, 4)]
        metrics_mean_std[model_name] = ms_dict

        mean_f1 = ms_dict["f1"][0]
        if mean_f1 > best_mean_f1:
            best_mean_f1 = mean_f1
            best_model_name = model_name

    json_disk_output = {
        "seeds": SEEDS,
        "models": all_seed_results,
        "metrics_mean_std": metrics_mean_std
    }
    with open(SEED_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(json_disk_output, f, indent=2)

    model_descriptions = generate_descriptions(params)

    stdout_output = {
        "ok": True,
        "seeds": SEEDS,
        "models_trained": MODEL_NAMES,
        "best_model": best_model_name,
        "model_descriptions": model_descriptions,
        "metrics": metrics_seed42,
        "metrics_mean_std": metrics_mean_std
    }

    print("<<<JSON_START>>>")
    print(json.dumps(stdout_output, indent=2))
    print("<<<JSON_END>>>")


if __name__ == "__main__":
    main()
