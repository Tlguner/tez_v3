import warnings
warnings.filterwarnings("ignore")

import os
import sys
import json
import time
import gc
import random
import joblib
import numpy as np
import scipy.sparse as sp

from resource_monitor import ResourceMonitor
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import MultinomialNB, GaussianNB
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, VotingClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

def main():
    base_run_dir = 'C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D2_ML_2026-11-29_02-38-30'
    train_x_path = os.path.join(base_run_dir, 'X_train.npz')
    test_x_path = os.path.join(base_run_dir, 'X_test.npz')
    train_y_path = os.path.join(base_run_dir, 'y_train.npy')
    test_y_path = os.path.join(base_run_dir, 'y_test.npy')
    params_path = os.path.join(base_run_dir, 'best_params.json')

    models_dir = os.path.join(base_run_dir, 'models')
    pred_dir = os.path.join(base_run_dir, 'predictions')
    seed_results_path = os.path.join(base_run_dir, 'seed_results.json')

    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(pred_dir, exist_ok=True)

    required_keys = [
        "LogisticRegression", "MultinomialNB", "GaussianNB", 
        "RandomForestClassifier", "LinearSVC", "SGDClassifier", "auto_model"
    ]

    if not os.path.exists(params_path):
        raise RuntimeError(f"Hyperparameters file not found at: {params_path}")

    with open(params_path, 'r', encoding='utf-8') as f:
        best_params = json.load(f)

    for key in required_keys:
        if key not in best_params:
            raise RuntimeError(f"Missing required hyperparameter key '{key}' in {params_path}")

    X_train = sp.load_npz(train_x_path)
    X_test = sp.load_npz(test_x_path)
    y_train = np.load(train_y_path).ravel().astype(int)
    y_test = np.load(test_y_path).ravel().astype(int)

    SEEDS = [42, 43, 44, 45, 46]
    MODEL_NAMES = [
        "LogisticRegression", "MultinomialNB", "GaussianNB", 
        "RandomForestClassifier", "LinearSVC", "SGDClassifier", 
        "VotingClassifier", "auto_model"
    ]

    lr_params = best_params["LogisticRegression"]
    mnb_params = best_params["MultinomialNB"]
    gnb_params = best_params["GaussianNB"]
    rf_params = best_params["RandomForestClassifier"]
    lsvc_params = best_params["LinearSVC"]
    sgd_params = best_params["SGDClassifier"]
    auto_params = best_params["auto_model"]

    model_descriptions = {
        "LogisticRegression": f"L2 Logistic Regression with parameters {lr_params}",
        "MultinomialNB": f"Multinomial Naive Bayes with smoothing alpha {mnb_params}",
        "GaussianNB": f"Gaussian Naive Bayes with variance smoothing {gnb_params}",
        "RandomForestClassifier": f"Random Forest Classifier with parameters {rf_params}",
        "LinearSVC": f"Linear Support Vector Classifier with parameters {lsvc_params}",
        "SGDClassifier": f"Stochastic Gradient Descent Classifier with parameters {sgd_params}",
        "VotingClassifier": f"LogisticRegression + RandomForestClassifier + LinearSVC: Soft voting hybrid ensemble combining LogisticRegression ({lr_params}), RandomForestClassifier ({rf_params}), and CalibratedClassifierCV(LinearSVC({lsvc_params}), method='sigmoid', cv=3)",
        "auto_model": f"HistGradientBoostingClassifier with parameters {auto_params}. Histogram-based gradient boosting converts sparse features to dense sub-matrices locally to effectively capture non-linear interactions and feature dependencies in high-dimensional text data."
    }

    models_seed_data = {m: [] for m in MODEL_NAMES}

    for model_name in MODEL_NAMES:
        for seed in SEEDS:
            random.seed(seed)
            np.random.seed(seed)

            requires_dense = model_name in ["GaussianNB", "auto_model"]

            if requires_dense:
                X_tr = X_train.toarray()
                X_te = X_test.toarray()
            else:
                X_tr = X_train
                X_te = X_test

            if model_name == "LogisticRegression":
                clf = LogisticRegression(random_state=seed, n_jobs=-1, **lr_params)
            elif model_name == "MultinomialNB":
                clf = MultinomialNB(**mnb_params)
            elif model_name == "GaussianNB":
                clf = GaussianNB(**gnb_params)
            elif model_name == "RandomForestClassifier":
                clf = RandomForestClassifier(random_state=seed, n_jobs=-1, **rf_params)
            elif model_name == "LinearSVC":
                clf = LinearSVC(random_state=seed, **lsvc_params)
            elif model_name == "SGDClassifier":
                clf = SGDClassifier(random_state=seed, n_jobs=-1, **sgd_params)
            elif model_name == "VotingClassifier":
                sub_lr = LogisticRegression(random_state=seed, n_jobs=-1, **lr_params)
                sub_rf = RandomForestClassifier(random_state=seed, n_jobs=-1, **rf_params)
                sub_lsvc = LinearSVC(random_state=seed, **lsvc_params)
                try:
                    calibrated_lsvc = CalibratedClassifierCV(estimator=sub_lsvc, method='sigmoid', cv=3)
                except TypeError:
                    calibrated_lsvc = CalibratedClassifierCV(base_estimator=sub_lsvc, method='sigmoid', cv=3)
                
                clf = VotingClassifier(
                    estimators=[
                        ('lr', sub_lr),
                        ('rf', sub_rf),
                        ('svc', calibrated_lsvc)
                    ],
                    voting='soft',
                    n_jobs=-1
                )
            elif model_name == "auto_model":
                clf = HistGradientBoostingClassifier(random_state=seed, **auto_params)

            monitor = ResourceMonitor()
            monitor.start()
            t0 = time.perf_counter()
            clf.fit(X_tr, y_train)
            fit_time = round(time.perf_counter() - t0, 4)
            res_metrics = monitor.stop()
            res_metrics["time_s"] = fit_time

            pred = clf.predict(X_te)

            if hasattr(clf, "predict_proba"):
                proba = clf.predict_proba(X_te)[:, 1]
            elif hasattr(clf, "decision_function"):
                proba = clf.decision_function(X_te)
            else:
                proba = pred.astype(np.float32)

            acc = float(accuracy_score(y_test, pred))
            prec = float(precision_score(y_test, pred, average='binary', zero_division=0))
            rec = float(recall_score(y_test, pred, average='binary', zero_division=0))
            f1 = float(f1_score(y_test, pred, average='binary', zero_division=0))

            seed_entry = {
                "seed": seed,
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
            }
            seed_entry.update(res_metrics)
            models_seed_data[model_name].append(seed_entry)

            pred_save_path = os.path.join(pred_dir, f"{model_name}_seed{seed}.npz")
            np.savez_compressed(pred_save_path, pred=pred.astype(np.int8), proba=proba.astype(np.float32))

            if seed == 42:
                model_save_path = os.path.join(models_dir, f"{model_name}.pkl")
                joblib.dump(clf, model_save_path)

            if requires_dense:
                del X_tr, X_te
                gc.collect()

    metrics_mean_std = {}
    metrics_seed42 = {}

    for model_name, seed_list in models_seed_data.items():
        metrics_mean_std[model_name] = {}
        
        for item in seed_list:
            if item["seed"] == 42:
                seed42_data = item.copy()
                del seed42_data["seed"]
                metrics_seed42[model_name] = seed42_data
                break

        metric_keys = [k for k in seed_list[0].keys() if k != "seed"]
        for key in metric_keys:
            vals = [item[key] for item in seed_list]
            mean_val = round(float(np.mean(vals)), 4)
            std_val = round(float(np.std(vals, ddof=0)), 4)
            metrics_mean_std[model_name][key] = [mean_val, std_val]

    seed_results_content = {
        "seeds": SEEDS,
        "models": models_seed_data,
        "metrics_mean_std": metrics_mean_std
    }
    with open(seed_results_path, 'w', encoding='utf-8') as f:
        json.dump(seed_results_content, f, indent=2)

    best_model = max(
        MODEL_NAMES,
        key=lambda m: metrics_mean_std[m]["f1"][0]
    )

    output_payload = {
        "ok": True,
        "seeds": SEEDS,
        "models_trained": MODEL_NAMES,
        "best_model": best_model,
        "model_descriptions": model_descriptions,
        "metrics": metrics_seed42,
        "metrics_mean_std": metrics_mean_std
    }

    print("<<<JSON_START>>>")
    print(json.dumps(output_payload, indent=2))
    print("<<<JSON_END>>>")

if __name__ == "__main__":
    main()
