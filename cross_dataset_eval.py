# -*- coding: utf-8 -*-
"""
Cross-dataset generalization (v3).  D1 -> D2 and D2 -> D1, classical ML and deep learning.

Run ONCE, after the four runs (D1-ML, D1-DL, D2-ML, D2-DL) are finished:

  python cross_dataset_eval.py --d1-ml <run> --d1-dl <run> --d2-ml <run> --d2-dl <run>

Protocol (SPEC 1.5 and 1.6):
  * Target set = the TEST rows of the target dataset (test_idx.npy of its run).
  * Every target test email whose exact text occurs in the SOURCE train or test rows is removed (count reported).
  * Near-duplicate audit: TF-IDF is fitted on the SOURCE training texts; for every remaining target test email
    the maximum cosine similarity to any source training email is computed.
    Shares >= 0.90, >= 0.80 and < 0.50 are reported.
  * Every source model (seed 42) is evaluated on (a) all remaining target test emails and
    (b) the "novel" subset with max similarity < 0.90. Generalization claims use (b).
  * Source vectorizer / tokenizer / scaler are used exactly as saved (nothing is refitted on the target).
Outputs: cross_dataset_results.json in thesis_pipeline/plots/ (read by generate_thesis_summary.py)
         and next to this script's run arguments (copy in the D1-ML run folder).
"""

import os
import sys
import io
import json
import pickle
import argparse
import importlib
import numpy as np
import pandas as pd
import joblib
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

if hasattr(sys.stdout, 'buffer'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
if hasattr(sys.stderr, 'buffer'):
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
NEAR_DUP_THRESHOLD = 0.90
META_COLS = ['url_count', 'has_ip', 'urgency_score', 'has_html']
DENSE_ONLY = {"GaussianNB", "auto_model"}   # sklearn models in this study that cannot take sparse input


# ------------------------------------------------------------------ loading
def load_run(run_dir):
    df = pd.read_csv(os.path.join(run_dir, "cleaned_dataset.csv"))
    tr = np.load(os.path.join(run_dir, "train_idx.npy"))
    te = np.load(os.path.join(run_dir, "test_idx.npy"))
    return {"dir": run_dir, "df": df, "train_idx": tr, "test_idx": te}


def check_same_split(a, b, name):
    """The ML and DL run of one dataset must have cleaned and split identically."""
    same = (len(a["df"]) == len(b["df"]) and np.array_equal(a["test_idx"], b["test_idx"])
            and np.array_equal(a["train_idx"], b["train_idx"])
            and (a["df"]["text"].values == b["df"]["text"].values).all())
    if not same:
        raise SystemExit(f"[ERROR] {name}: ML and DL runs have different cleaned data or splits. "
                         "Cross-dataset comparison would not be paired. Stop.")


# ------------------------------------------------------------------ metrics
def metrics(y, pred, score):
    out = {"n": int(len(y)),
           "accuracy": float(accuracy_score(y, pred)),
           "precision": float(precision_score(y, pred, zero_division=0)),
           "recall": float(recall_score(y, pred, zero_division=0)),
           "f1": float(f1_score(y, pred, zero_division=0))}
    try:
        out["roc_auc"] = float(roc_auc_score(y, score)) if score is not None and len(np.unique(y)) == 2 else None
    except Exception:
        out["roc_auc"] = None
    return out


# ------------------------------------------------------------------ near duplicates
def max_cosine(src_texts, tgt_texts, chunk=500):
    vec = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), sublinear_tf=True)
    S = vec.fit_transform(src_texts)
    T = vec.transform(tgt_texts)
    S_t = S.T.tocsc()
    best = np.zeros(T.shape[0], dtype=np.float32)
    for i in range(0, T.shape[0], chunk):
        block = (T[i:i + chunk] @ S_t)
        best[i:i + chunk] = block.max(axis=1).toarray().ravel()
    return best


# ------------------------------------------------------------------ ML evaluation
def eval_ml(src, tgt_df):
    vec = pickle.load(open(os.path.join(src["dir"], "vectorizer.pkl"), "rb"))
    assert isinstance(vec, dict) and {'tfidf', 'scaler', 'meta_columns'} <= set(vec), "ML vectorizer.pkl has the wrong format"
    X_all = sp.hstack([vec['tfidf'].transform(tgt_df['text'].astype(str)),
                       sp.csr_matrix(vec['scaler'].transform(tgt_df[vec['meta_columns']].values.astype(float)))]).tocsr()
    models_dir = os.path.join(src["dir"], "models")
    scores = {}
    for fn in sorted(os.listdir(models_dir)):
        if not fn.endswith(".pkl"):
            continue
        name = fn[:-4]
        model = joblib.load(os.path.join(models_dir, fn))
        preds, sc = [], []
        for i in range(0, X_all.shape[0], 2000):
            Xb = X_all[i:i + 2000]
            if name in DENSE_ONLY:
                Xb = Xb.toarray()
            preds.append(np.ravel(model.predict(Xb)).astype(int))
            if hasattr(model, "predict_proba"):
                sc.append(model.predict_proba(Xb)[:, 1])
            elif hasattr(model, "decision_function"):
                sc.append(np.ravel(model.decision_function(Xb)))
        scores[name] = (np.concatenate(preds), np.concatenate(sc) if sc else None)
        print(f"    ML {name} done", flush=True)
    return scores


# ------------------------------------------------------------------ DL evaluation
def pad_pre(seqs, maxlen):
    """Keras pad_sequences(padding='pre', truncating='post'), without importing TensorFlow."""
    out = np.zeros((len(seqs), maxlen), dtype=np.int64)
    for i, s in enumerate(seqs):
        s = s[:maxlen]
        if len(s):
            out[i, maxlen - len(s):] = s
    return out


def eval_dl(src, tgt_df):
    import torch
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    vec = pickle.load(open(os.path.join(src["dir"], "vectorizer.pkl"), "rb"))
    assert isinstance(vec, dict) and 'tokenizer' in vec, "DL vectorizer.pkl has the wrong format"
    assert vec.get('padding') == 'pre' and vec.get('truncating') == 'post', "unexpected padding settings"
    seqs = vec['tokenizer'].texts_to_sequences(tgt_df['text'].astype(str).tolist())
    X = torch.tensor(pad_pre(seqs, int(vec['maxlen'])), dtype=torch.long)

    # each run carries its OWN auto_DL_models.py (written by the agent): import that one, not another run's
    models_dir = os.path.abspath(os.path.join(src["dir"], "models"))
    sys.modules.pop("auto_DL_models", None)
    sys.path.insert(0, models_dir)
    try:
        importlib.import_module("auto_DL_models")
        scores = {}
        for fn in sorted(os.listdir(models_dir)):
            if not fn.endswith(".h5"):
                continue
            name = fn[:-3]
            model = torch.load(os.path.join(models_dir, fn), map_location=device, weights_only=False).to(device).eval()
            probs = []
            with torch.no_grad():
                for i in range(0, len(X), 512):
                    probs.append(model(X[i:i + 512].to(device)).reshape(-1).cpu().numpy())
            p = np.concatenate(probs)
            scores[name] = ((p >= 0.5).astype(int), p)
            print(f"    DL {name} done", flush=True)
    finally:
        sys.path.remove(models_dir)
        sys.modules.pop("auto_DL_models", None)
    return scores


# ------------------------------------------------------------------ one direction
def run_direction(label, src_ml, src_dl, tgt_ml):
    print(f"\n=== {label} ===", flush=True)
    src_df = src_ml["df"]
    src_train = src_df.iloc[src_ml["train_idx"]]
    src_test = src_df.iloc[src_ml["test_idx"]]
    tgt_test = tgt_ml["df"].iloc[tgt_ml["test_idx"]].reset_index(drop=True)

    seen = set(src_train["text"].astype(str)) | set(src_test["text"].astype(str))
    keep = ~tgt_test["text"].astype(str).isin(seen).values
    removed = int((~keep).sum())
    tgt = tgt_test[keep].reset_index(drop=True)
    y = tgt["label"].astype(int).values
    print(f"  target test emails: {len(tgt_test)}; exact overlap with source removed: {removed}; evaluated: {len(tgt)}", flush=True)

    sim = max_cosine(src_train["text"].astype(str).tolist(), tgt["text"].astype(str).tolist())
    novel = sim < NEAR_DUP_THRESHOLD
    sim_report = {"threshold": NEAR_DUP_THRESHOLD,
                  "share_ge_0.90": float((sim >= 0.90).mean()),
                  "share_ge_0.80": float((sim >= 0.80).mean()),
                  "share_lt_0.50": float((sim < 0.50).mean()),
                  "n_novel": int(novel.sum()), "n_near_duplicate": int((~novel).sum())}
    print(f"  near-duplicates (>=0.90): {sim_report['share_ge_0.90']*100:.2f}%; novel: {sim_report['n_novel']}", flush=True)

    result = {"source_run_ml": src_ml["dir"], "source_run_dl": src_dl["dir"],
              "n_target_test": int(len(tgt_test)), "removed_exact_overlap": removed,
              "n_evaluated": int(len(tgt)), "class_balance_evaluated": {"0": int((y == 0).sum()), "1": int((y == 1).sum())},
              "similarity": sim_report, "ML": {}, "DL": {}}
    for mode, fn, src in (("ML", eval_ml, src_ml), ("DL", eval_dl, src_dl)):
        for name, (pred, sc) in fn(src, tgt).items():
            result[mode][name] = {"all": metrics(y, pred, sc),
                                  "novel": metrics(y[novel], pred[novel], None if sc is None else sc[novel]) if novel.sum() > 0 else None}
    return result


def main():
    ap = argparse.ArgumentParser()
    for k in ("d1_ml", "d1_dl", "d2_ml", "d2_dl"):
        ap.add_argument("--" + k.replace("_", "-"), required=True, dest=k)
    a = ap.parse_args()
    for k, v in vars(a).items():
        if not os.path.isdir(v):
            raise SystemExit(f"[ERROR] {k}: not a directory: {v}")

    d1_ml, d1_dl, d2_ml, d2_dl = (load_run(os.path.abspath(p)) for p in (a.d1_ml, a.d1_dl, a.d2_ml, a.d2_dl))
    check_same_split(d1_ml, d1_dl, "D1")
    check_same_split(d2_ml, d2_dl, "D2")

    out = {"protocol": "SPEC 1.5/1.6: exact overlap removed; near-duplicate threshold 0.90; seed-42 models; "
                       "TF-IDF(50000, 1-2gram, sublinear) fitted on source train for similarity",
           "D1_to_D2": run_direction("D1 -> D2", d1_ml, d1_dl, d2_ml),
           "D2_to_D1": run_direction("D2 -> D1", d2_ml, d2_dl, d1_ml)}

    plots = os.path.join(REPO_DIR, "thesis_pipeline", "plots")
    os.makedirs(plots, exist_ok=True)
    for path in (os.path.join(plots, "cross_dataset_results.json"), os.path.join(a.d1_ml, "cross_dataset_results.json")):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
    print("\n[SUCCESS] cross_dataset_results.json written")


if __name__ == "__main__":
    main()
