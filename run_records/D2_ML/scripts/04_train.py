import gc
import json
import os
import random
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import joblib
import numpy as np
import scipy.sparse
from resource_monitor import ResourceMonitor
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.svm import LinearSVC


def main():
    base_run_dir = "C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D2_ML_2026-11-29_02-38-30"
    train_x_path = os.path.join(base_run_dir, "X_train.npz")
    test_x_path = os.path.join(base_run_dir, "X_test.npz")
    train_y_path = os.path.join(base_run_dir, "y_train.npy")
    test_y_path = os.path.join(base_run_dir, "y_test.npy")
    params_path = os.path.join(base_run_dir, "best_params.json")

    run_dir = os.path.dirname(os.path.join(base_run_dir, "models"))
    models_dir = os.path.join(run_dir, "models")
    preds_dir = os.path.join(run_dir, "predictions")

    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(preds_dir, exist_ok=True)

    required_keys = [
        "LogisticRegression",
        "MultinomialNB",
        "GaussianNB",
        "RandomForestClassifier",
        "LinearSVC",
        "SGDClassifier",
        "auto_model",
    ]

    if not os.path.exists(params_path):
        raise FileNotFoundError(
            f"Hyperparameter file not found at: {params_path}"
        )

    with open(params_path, "r", encoding="utf-8") as f:
        best_params = json.load(f)

    for key in required_keys:
        if key not in best_params:
            raise KeyError(
                f"Missing required model hyperparameter key '{key}' in {params_path}"
            )

    X_train = scipy.sparse.load_npz(train_x_path)
    X_test = scipy.sparse.load_npz(test_x_path)
    y_train = np.load(train_y_path).ravel().astype(int)
    y_test = np.load(test_y_path).ravel().astype(int)

    SEEDS = [42, 43, 44, 45, 46]
    ORDER = [
        "LogisticRegression",
        "MultinomialNB",
        "RandomForestClassifier",
        "LinearSVC",
        "SGDClassifier",
        "VotingClassifier",
        "GaussianNB",
        "auto_model",
    ]

    per_seed_results = {m: [] for m in ORDER}

    for m_name in ORDER:
        for seed in SEEDS:
            random.seed(seed)
            np.random.seed(seed)

            lr_p = dict(best_params["LogisticRegression"])
            mnb_p = dict(best_params["MultinomialNB"])
            gnb_p = dict(best_params["GaussianNB"])
            rf_p = dict(best_params["RandomForestClassifier"])
            lsvc_p = dict(best_params["LinearSVC"])
            sgd_p = dict(best_params["SGDClassifier"])
            auto_p = dict(best_params["auto_model"])

            is_dense_model = m_name in ["GaussianNB", "auto_model"]

            if m_name == "LogisticRegression":
                model = LogisticRegression(**lr_p, random_state=seed, n_jobs=-1)
            elif m_name == "MultinomialNB":
                model = MultinomialNB(**mnb_p)
            elif m_name == "GaussianNB":
                model = GaussianNB(**gnb_p)
            elif m_name == "RandomForestClassifier":
                model = RandomForestClassifier(
                    **rf_p, random_state=seed, n_jobs=-1
                )
            elif m_name == "LinearSVC":
                model = LinearSVC(**lsvc_p, random_state=seed)
            elif m_name == "SGDClassifier":
                model = SGDClassifier(**sgd_p, random_state=seed, n_jobs=-1)
            elif m_name == "VotingClassifier":
                clf1 = LogisticRegression(**lr_p, random_state=seed, n_jobs=-1)
                clf2 = RandomForestClassifier(
                    **rf_p, random_state=seed, n_jobs=-1
                )
                clf3_base = LinearSVC(**lsvc_p, random_state=seed)
                clf3 = CalibratedClassifierCV(
                    clf3_base, method="sigmoid", cv=3
                )
                model = VotingClassifier(
                    estimators=[
                        ("lr", clf1),
                        ("rf", clf2),
                        ("svc", clf3),
                    ],
                    voting="soft",
                    n_jobs=-1,
                )
            elif m_name == "auto_model":
                model = HistGradientBoostingClassifier(
                    **auto_p, random_state=seed
                )
            else:
                raise ValueError(f"Unknown model name: {m_name}")

            monitor = ResourceMonitor()
            monitor.start()
            t0 = time.perf_counter()

            if is_dense_model:
                X_tr_curr = X_train.toarray()
                X_te_curr = X_test.toarray()
                model.fit(X_tr_curr, y_train)
            else:
                X_tr_curr = X_train
                X_te_curr = X_test
                model.fit(X_tr_curr, y_train)

            fit_time_s = round(time.perf_counter() - t0, 4)
            res_metrics = monitor.stop()

            pred = model.predict(X_te_curr)

            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(X_te_curr)[:, 1]
            elif hasattr(model, "decision_function"):
                proba = model.decision_function(X_te_curr)
            else:
                proba = pred.astype(float)

            acc = float(accuracy_score(y_test, pred))
            prec = float(precision_score(y_test, pred, average="binary"))
            rec = float(recall_score(y_test, pred, average="binary"))
            f1 = float(f1_score(y_test, pred, average="binary"))

            pred_save_path = os.path.join(
                preds_dir, f"{m_name}_seed{seed}.npz"
            )
            np.savez_compressed(
                pred_save_path,
                pred=pred.astype(np.int8),
                proba=proba.astype(np.float32),
            )

            if seed == 42:
                model_save_path = os.path.join(models_dir, f"{m_name}.pkl")
                joblib.dump(model, model_save_path)

            seed_entry = {
                "seed": seed,
                "accuracy": round(acc, 5),
                "precision": round(prec, 5),
                "recall": round(rec, 5),
                "f1": round(f1, 5),
                "time_s": fit_time_s,
            }
            for k, v in res_metrics.items():
                if k not in seed_entry:
                    seed_entry[k] = v

            per_seed_results[m_name].append(seed_entry)

            if is_dense_model:
                del X_tr_curr, X_te_curr
            del model, pred, proba
            gc.collect()

    metrics_mean_std = {}
    seed_42_metrics = {}

    for m_name in ORDER:
        runs = per_seed_results[m_name]
        s42 = next(r for r in runs if r["seed"] == 42)
        seed_42_metrics[m_name] = s42

        m_summary = {}
        keys_to_aggregate = [
            k for k in s42.keys() if k != "seed" and isinstance(s42[k], (int, float))
        ]
        for key in keys_to_aggregate:
            vals = [r[key] for r in runs]
            mean_val = float(np.mean(vals))
            std_val = float(np.std(vals, ddof=0))
            m_summary[key] = [round(mean_val, 5), round(std_val, 5)]

        metrics_mean_std[m_name] = m_summary

    best_model_name = max(
        ORDER, key=lambda m: metrics_mean_std[m]["f1"][0]
    )

    seed_results_data = {
        "seeds": SEEDS,
        "models": per_seed_results,
        "metrics_mean_std": metrics_mean_std,
    }

    seed_results_path = os.path.join(run_dir, "seed_results.json")
    with open(seed_results_path, "w", encoding="utf-8") as f:
        json.dump(seed_results_data, f, indent=2)

    model_descriptions = {
        "LogisticRegression": f"LogisticRegression with tuned parameters: {best_params['LogisticRegression']}.",
        "MultinomialNB": f"MultinomialNB with tuned parameters: {best_params['MultinomialNB']}.",
        "GaussianNB": f"GaussianNB with tuned parameters: {best_params['GaussianNB']}.",
        "RandomForestClassifier": f"RandomForestClassifier with tuned parameters: {best_params['RandomForestClassifier']}.",
        "LinearSVC": f"LinearSVC with tuned parameters: {best_params['LinearSVC']}.",
        "SGDClassifier": f"SGDClassifier with tuned parameters: {best_params['SGDClassifier']}.",
        "VotingClassifier": (
            "VotingClassifier soft ensemble combining 3 base estimators: "
            f"1) LogisticRegression({best_params['LogisticRegression']}), "
            f"2) RandomForestClassifier({best_params['RandomForestClassifier']}), and "
            f"3) CalibratedClassifierCV(LinearSVC({best_params['LinearSVC']}), method='sigmoid', cv=3)."
        ),
        "auto_model": (
            f"HistGradientBoostingClassifier with tuned parameters: {best_params['auto_model']}. "
            "Gradient boosting on dense TF-IDF representations enables tree ensembles to split on continuous feature frequency boundaries, "
            "capturing non-linear interactions between key vocabulary terms that linear baselines may miss."
        ),
    }

    final_output = {
        "ok": True,
        "seeds": SEEDS,
        "models_trained": ORDER,
        "best_model": best_model_name,
        "model_descriptions": model_descriptions,
        "metrics": seed_42_metrics,
        "metrics_mean_std": metrics_mean_std,
    }

    print("<<<JSON_START>>>")
    print(json.dumps(final_output, indent=2))
    print("<<<JSON_END>>>")


if __name__ == "__main__":
    main()
