import warnings
warnings.filterwarnings("ignore")

import os
import json
import random
import time
import gc
import joblib
import numpy as np
import scipy.sparse

from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import MultinomialNB, GaussianNB
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, HistGradientBoostingClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from resource_monitor import ResourceMonitor

def main():
    train_x_path = 'C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_18-42-28/X_train.npz'
    test_x_path = 'C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_18-42-28/X_test.npz'
    train_y_path = 'C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_18-42-28/y_train.npy'
    test_y_path = 'C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_18-42-28/y_test.npy'
    params_path = 'C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_18-42-28/best_params.json'

    run_dir = os.path.dirname('C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_18-42-28/models')
    predictions_dir = os.path.join(run_dir, "predictions")
    models_dir = os.path.join(run_dir, "models")
    os.makedirs(predictions_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    if not os.path.exists(params_path):
        raise FileNotFoundError(f"Hyperparameters file not found at: {params_path}")

    with open(params_path, 'r', encoding='utf-8') as f:
        best_params = json.load(f)

    required_keys = [
        "LogisticRegression", "MultinomialNB", "GaussianNB",
        "RandomForestClassifier", "LinearSVC", "SGDClassifier", "auto_model"
    ]
    for key in required_keys:
        if key not in best_params:
            raise ValueError(f"Missing required hyperparameter key '{key}' in {params_path}")

    X_train = scipy.sparse.load_npz(train_x_path)
    X_test = scipy.sparse.load_npz(test_x_path)
    y_train = np.ravel(np.load(train_y_path)).astype(int)
    y_test = np.ravel(np.load(test_y_path)).astype(int)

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

    model_descriptions = {
        "LogisticRegression": f"LogisticRegression with tuned parameters {best_params['LogisticRegression']}",
        "MultinomialNB": f"MultinomialNB with tuned parameters {best_params['MultinomialNB']}",
        "GaussianNB": f"GaussianNB with tuned parameters {best_params['GaussianNB']}",
        "RandomForestClassifier": f"RandomForestClassifier with tuned parameters {best_params['RandomForestClassifier']}",
        "LinearSVC": f"LinearSVC with tuned parameters {best_params['LinearSVC']}",
        "SGDClassifier": f"SGDClassifier with tuned parameters {best_params['SGDClassifier']}",
        "VotingClassifier": f"VotingClassifier (soft voting) with members LogisticRegression + RandomForestClassifier + LinearSVC with parameters: LogisticRegression: {best_params['LogisticRegression']}, RandomForestClassifier: {best_params['RandomForestClassifier']}, LinearSVC: {best_params['LinearSVC']}",
        "auto_model": f"HistGradientBoostingClassifier with tuned parameters {best_params['auto_model']}. HistGradientBoostingClassifier enables non-linear decision boundary modeling over engineered feature representations with histogram binning."
    }

    all_seed_results = {m: [] for m in MODEL_NAMES}

    for model_name in MODEL_NAMES:
        for s in SEEDS:
            random.seed(s)
            np.random.seed(s)

            needs_dense = model_name in ["GaussianNB", "auto_model"]

            if needs_dense:
                X_tr_fit = X_train.toarray()
                X_te_pred = X_test.toarray()
            else:
                X_tr_fit = X_train
                X_te_pred = X_test

            if model_name == "LogisticRegression":
                lr_p = dict(best_params["LogisticRegression"])
                lr_p["random_state"] = s
                lr_p.setdefault("n_jobs", -1)
                clf = LogisticRegression(**lr_p)

            elif model_name == "MultinomialNB":
                mnb_p = dict(best_params["MultinomialNB"])
                mnb_p.pop("random_state", None)
                mnb_p.pop("n_jobs", None)
                clf = MultinomialNB(**mnb_p)

            elif model_name == "GaussianNB":
                gnb_p = dict(best_params["GaussianNB"])
                gnb_p.pop("random_state", None)
                gnb_p.pop("n_jobs", None)
                clf = GaussianNB(**gnb_p)

            elif model_name == "RandomForestClassifier":
                rf_p = dict(best_params["RandomForestClassifier"])
                rf_p["random_state"] = s
                rf_p.setdefault("n_jobs", -1)
                clf = RandomForestClassifier(**rf_p)

            elif model_name == "LinearSVC":
                svc_p = dict(best_params["LinearSVC"])
                svc_p["random_state"] = s
                svc_p.pop("n_jobs", None)
                clf = LinearSVC(**svc_p)

            elif model_name == "SGDClassifier":
                sgd_p = dict(best_params["SGDClassifier"])
                sgd_p["random_state"] = s
                sgd_p.setdefault("n_jobs", -1)
                clf = SGDClassifier(**sgd_p)

            elif model_name == "VotingClassifier":
                lr_member = LogisticRegression(**{**best_params["LogisticRegression"], "random_state": s, "n_jobs": -1})
                rf_member = RandomForestClassifier(**{**best_params["RandomForestClassifier"], "random_state": s, "n_jobs": -1})
                svc_p = dict(best_params["LinearSVC"])
                svc_p.pop("n_jobs", None)
                svc_base = LinearSVC(**svc_p, random_state=s)
                cal_svc = CalibratedClassifierCV(svc_base, method='sigmoid', cv=3)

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
                auto_p = dict(best_params["auto_model"])
                auto_p["random_state"] = s
                auto_p.pop("n_jobs", None)
                clf = HistGradientBoostingClassifier(**auto_p)

            monitor = ResourceMonitor()
            monitor.start()
            t0 = time.perf_counter()
            clf.fit(X_tr_fit, y_train)
            time_s = round(time.perf_counter() - t0, 4)
            resource_metrics = monitor.stop()

            pred = clf.predict(X_te_pred)

            if hasattr(clf, "predict_proba"):
                proba = clf.predict_proba(X_te_pred)[:, 1]
            elif hasattr(clf, "decision_function"):
                proba = clf.decision_function(X_te_pred)
            else:
                proba = pred.astype(np.float32)

            if needs_dense:
                del X_tr_fit, X_te_pred
                gc.collect()

            acc = float(accuracy_score(y_test, pred))
            prec = float(precision_score(y_test, pred, average='binary', zero_division=0))
            rec = float(recall_score(y_test, pred, average='binary', zero_division=0))
            f1 = float(f1_score(y_test, pred, average='binary', zero_division=0))

            pred_save_path = os.path.join(predictions_dir, f"{model_name}_seed{s}.npz")
            np.savez_compressed(pred_save_path, pred=pred.astype(np.int8), proba=proba.astype(np.float32))

            if s == 42:
                model_save_path = os.path.join(models_dir, f"{model_name}.pkl")
                joblib.dump(clf, model_save_path)

            res_dict = {
                "seed": s,
                "accuracy": round(acc, 5),
                "precision": round(prec, 5),
                "recall": round(rec, 5),
                "f1": round(f1, 5),
                "time_s": time_s
            }
            if isinstance(resource_metrics, dict):
                res_dict.update(resource_metrics)

            all_seed_results[model_name].append(res_dict)

    metrics_mean_std = {}
    seed_42_metrics = {}
    best_model_name = None
    best_mean_f1 = -1.0

    for model_name in MODEL_NAMES:
        seed_list = all_seed_results[model_name]
        s42_res = next(r for r in seed_list if r["seed"] == 42)
        seed_42_metrics[model_name] = s42_res

        model_summary = {}
        metric_keys = ["accuracy", "precision", "recall", "f1", "time_s"]
        for k in s42_res.keys():
            if k not in metric_keys and k != "seed" and isinstance(s42_res[k], (int, float)):
                metric_keys.append(k)

        for mk in metric_keys:
            vals = [r[mk] for r in seed_list if mk in r]
            if vals:
                mean_v = float(np.mean(vals))
                std_v = float(np.std(vals, ddof=0))
                model_summary[mk] = [round(mean_v, 5), round(std_v, 5)]

        metrics_mean_std[model_name] = model_summary

        mean_f1 = model_summary["f1"][0]
        if mean_f1 > best_mean_f1:
            best_mean_f1 = mean_f1
            best_model_name = model_name

    seed_results_data = {
        "seeds": SEEDS,
        "models": all_seed_results,
        "metrics_mean_std": metrics_mean_std
    }

    seed_results_path = os.path.join(run_dir, "seed_results.json")
    with open(seed_results_path, 'w', encoding='utf-8') as f:
        json.dump(seed_results_data, f, indent=2)

    output_payload = {
        "ok": True,
        "seeds": SEEDS,
        "models_trained": MODEL_NAMES,
        "best_model": best_model_name,
        "model_descriptions": model_descriptions,
        "metrics": seed_42_metrics,
        "metrics_mean_std": metrics_mean_std
    }

    print("<<<JSON_START>>>")
    print(json.dumps(output_payload, indent=2))
    print("<<<JSON_END>>>")

if __name__ == "__main__":
    main()
