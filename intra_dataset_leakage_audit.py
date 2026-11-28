# -*- coding: utf-8 -*-
"""
Within-dataset near-duplicate (leakage) audit. Run once per finished run (ML or DL), no retraining:

  python intra_dataset_leakage_audit.py <run_dir>

Exact duplicates are already removed before the split. This script measures what remains: for every TEST email the
maximum cosine similarity to any TRAIN email (TF-IDF fitted on the train texts only, 50,000 features, 1-2 grams,
sublinear tf; same recipe as cross_dataset_eval.py). Reported:
  * share of test emails with similarity >= 0.90 / >= 0.80 / < 0.50
  * for every model and seed saved in <run_dir>/predictions: accuracy on (a) all test emails,
    (b) the NOVEL subset (similarity < 0.90), (c) the NEAR-DUPLICATE subset (>= 0.90); mean and std (ddof=0) over seeds.
Output: <run_dir>/intra_leakage_audit.json. Nothing in the run is modified.
"""
import os, sys, json, glob, re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

THRESH = 0.90


def max_cosine(train_texts, test_texts, chunk=500):
    vec = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), sublinear_tf=True)
    S = vec.fit_transform(train_texts)
    T = vec.transform(test_texts)
    St = S.T.tocsc()
    best = np.zeros(T.shape[0], dtype=np.float32)
    for i in range(0, T.shape[0], chunk):
        best[i:i + chunk] = (T[i:i + chunk] @ St).max(axis=1).toarray().ravel()
    return best


def main():
    run = os.path.abspath(sys.argv[1])
    df = pd.read_csv(os.path.join(run, "cleaned_dataset.csv"))
    tr = np.load(os.path.join(run, "train_idx.npy")); te = np.load(os.path.join(run, "test_idx.npy"))
    y = np.ravel(np.load(os.path.join(run, "y_test.npy"))).astype(int)
    assert len(y) == len(te) and (df.iloc[te]["label"].astype(int).values == y).all(), "labels do not match test_idx"
    sim = max_cosine(df.iloc[tr]["text"].astype(str).tolist(), df.iloc[te]["text"].astype(str).tolist())
    novel = sim < THRESH
    out = {"run": run, "n_test": int(len(te)), "threshold": THRESH,
           "share_ge_0.90": float((sim >= 0.90).mean()), "share_ge_0.80": float((sim >= 0.80).mean()),
           "share_lt_0.50": float((sim < 0.50).mean()), "n_novel": int(novel.sum()), "n_near_duplicate": int((~novel).sum()),
           "models": {}}
    print(f"test emails {len(te)}; sim>=0.90: {out['share_ge_0.90']*100:.2f}%  >=0.80: {out['share_ge_0.80']*100:.2f}%  <0.50: {out['share_lt_0.50']*100:.2f}%")
    per = {}
    for path in sorted(glob.glob(os.path.join(run, "predictions", "*_seed*.npz"))):
        m = re.match(r"(.+)_seed(\d+)\.npz$", os.path.basename(path))
        pred = np.load(path)["pred"].astype(int)
        ok = pred == y
        d = per.setdefault(m.group(1), {"all": [], "novel": [], "near_duplicate": []})
        d["all"].append(ok.mean()); d["novel"].append(ok[novel].mean() if novel.any() else np.nan)
        d["near_duplicate"].append(ok[~novel].mean() if (~novel).any() else np.nan)
    for name, d in per.items():
        out["models"][name] = {k: [round(float(np.nanmean(v)), 4), round(float(np.nanstd(v)), 4)] for k, v in d.items()}
        print(f"  {name:24s} all {out['models'][name]['all'][0]:.4f}  novel {out['models'][name]['novel'][0]:.4f}  near-dup {out['models'][name]['near_duplicate'][0]:.4f}")
    with open(os.path.join(run, "intra_leakage_audit.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("[SUCCESS] intra_leakage_audit.json written")


if __name__ == "__main__":
    main()
