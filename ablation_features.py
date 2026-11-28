# -*- coding: utf-8 -*-
"""
Feature ablation for the classical ML models (SPEC 7.4), run AFTER an ML run is finished.

  python ablation_features.py <ml_run_dir>

Uses the matrices, labels, vectorizer and tuned hyperparameters of that run (nothing is re-tuned, nothing is refitted
on the test set). The last len(meta_columns) columns of X are the metadata features, the others are TF-IDF.
Variants:  full (TF-IDF + metadata) | tfidf_only | meta_only
Models:    every classical model that accepts sparse input and is cheap: LogisticRegression, LinearSVC,
           SGDClassifier, MultinomialNB, RandomForestClassifier  (not selected by test results).
Each (model, variant) is fitted once per seed in [42..46]; mean and population std (ddof=0) are reported.
Seed-42 predictions of 'full' and 'tfidf_only' are compared with McNemar (continuity corrected).
Output: <run_dir>/ablation_results.json
"""
import os, sys, json, pickle, warnings
import numpy as np
import scipy.sparse as sp
from scipy.stats import chi2
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

warnings.filterwarnings("ignore")
SEEDS = [42, 43, 44, 45, 46]


def make(name, p, seed):
    p = dict(p)
    if name == "LogisticRegression":
        return LogisticRegression(**p, random_state=seed)
    if name == "LinearSVC":
        return LinearSVC(**p, random_state=seed)
    if name == "SGDClassifier":
        return SGDClassifier(**p, random_state=seed)
    if name == "MultinomialNB":
        return MultinomialNB(**p)
    if name == "RandomForestClassifier":
        return RandomForestClassifier(**p, random_state=seed, n_jobs=-1)
    raise ValueError(name)


def mcnemar(pa, pb, y):
    ca, cb = pa == y, pb == y
    b, c = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
    if b + c == 0:
        return {"b": b, "c": c, "statistic": 0.0, "p_value": 1.0}
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    return {"b": b, "c": c, "statistic": float(stat), "p_value": float(chi2.sf(stat, 1))}


def main():
    run = os.path.abspath(sys.argv[1])
    Xtr = sp.load_npz(os.path.join(run, "X_train.npz")).tocsr()
    Xte = sp.load_npz(os.path.join(run, "X_test.npz")).tocsr()
    ytr = np.ravel(np.load(os.path.join(run, "y_train.npy"))).astype(int)
    yte = np.ravel(np.load(os.path.join(run, "y_test.npy"))).astype(int)
    vec = pickle.load(open(os.path.join(run, "vectorizer.pkl"), "rb"))
    n_meta = len(vec["meta_columns"])
    n_tfidf = Xtr.shape[1] - n_meta
    params = json.load(open(os.path.join(run, "best_params.json")))
    print(f"[INFO] {Xtr.shape[1]} columns = {n_tfidf} TF-IDF + {n_meta} metadata", flush=True)

    variants = {
        "full": (Xtr, Xte),
        "tfidf_only": (Xtr[:, :n_tfidf], Xte[:, :n_tfidf]),
        "meta_only": (Xtr[:, n_tfidf:], Xte[:, n_tfidf:]),
    }
    out = {"run": run, "n_tfidf": n_tfidf, "n_meta": n_meta, "seeds": SEEDS, "models": {}}
    for name in ["LogisticRegression", "LinearSVC", "SGDClassifier", "MultinomialNB", "RandomForestClassifier"]:
        res, p42 = {}, {}
        for vname, (A, B) in variants.items():
            accs, f1s = [], []
            for seed in SEEDS:
                np.random.seed(seed)
                m = make(name, params[name], seed).fit(A, ytr)
                pred = m.predict(B)
                accs.append(accuracy_score(yte, pred)); f1s.append(f1_score(yte, pred))
                if seed == 42:
                    p42[vname] = pred
            res[vname] = {"accuracy": [round(float(np.mean(accs)), 4), round(float(np.std(accs)), 4)],
                          "f1": [round(float(np.mean(f1s)), 4), round(float(np.std(f1s)), 4)]}
            print(f"  {name:24s} {vname:10s} acc {res[vname]['accuracy'][0]:.4f} f1 {res[vname]['f1'][0]:.4f}", flush=True)
        res["delta_full_minus_tfidf_only_accuracy"] = round(res["full"]["accuracy"][0] - res["tfidf_only"]["accuracy"][0], 4)
        res["mcnemar_full_vs_tfidf_only_seed42"] = mcnemar(p42["full"], p42["tfidf_only"], yte)
        out["models"][name] = res
    with open(os.path.join(run, "ablation_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("[SUCCESS] ablation_results.json written")


if __name__ == "__main__":
    main()
