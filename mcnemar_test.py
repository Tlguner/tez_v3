# -*- coding: utf-8 -*-
"""
McNemar significance tests (v3).

Reads the test predictions that the training step already saved
(<run_dir>/predictions/<model>_seed42.npz, keys: pred, proba) and the test labels
(<run_dir>/y_test.npy). No model is loaded and nothing is re-predicted.

- ALL model pairs inside the run are tested (not only champion vs. the rest).
- Continuity-corrected McNemar chi-square test, seed-42 models.
- Holm step-down correction over all pairs of the run; raw and corrected p-values are saved.
- Optional: pass a second run directory (the ML or DL counterpart on the SAME dataset/split)
  to also test every cross-mode pair. The test labels of both runs must be identical.

Usage: python mcnemar_test.py <run_dir> [counterpart_run_dir]
"""

import os
import sys
import json
import glob
import io
import itertools
import numpy as np
from scipy.stats import chi2

if hasattr(sys.stdout, 'buffer'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
if hasattr(sys.stderr, 'buffer'):
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
SEED = 42


def load_run(run_dir):
    """Returns (y_test, {model_name: pred}) for the seed-42 predictions of a run."""
    y_path = os.path.join(run_dir, "y_test.npy")
    if not os.path.exists(y_path):
        raise FileNotFoundError(f"Missing {y_path}")
    y = np.ravel(np.load(y_path)).astype(int)
    preds = {}
    pattern = os.path.join(run_dir, "predictions", f"*_seed{SEED}.npz")
    for path in sorted(glob.glob(pattern)):
        name = os.path.basename(path)[: -len(f"_seed{SEED}.npz")]
        p = np.load(path)["pred"].astype(int)
        if len(p) != len(y):
            print(f"[WARN] {name}: {len(p)} predictions but {len(y)} labels, skipped")
            continue
        preds[name] = p
    if not preds:
        raise FileNotFoundError(f"No seed-{SEED} prediction files found in {pattern}")
    return y, preds


def mcnemar(pred_a, pred_b, y, name_a, name_b):
    ca, cb = (pred_a == y), (pred_b == y)
    a = int(np.sum(ca & cb))
    b = int(np.sum(ca & ~cb))      # A right, B wrong
    c = int(np.sum(~ca & cb))      # A wrong, B right
    d = int(np.sum(~ca & ~cb))
    if b + c > 0:
        stat = float((abs(b - c) - 1) ** 2 / (b + c))
        p = float(chi2.sf(stat, df=1))
    else:
        stat, p = 0.0, 1.0
    return {
        "pair": f"{name_a} vs {name_b}",
        "model_A": name_a,
        "model_B": name_b,
        "accuracy_A": round(float(np.mean(ca)), 4),
        "accuracy_B": round(float(np.mean(cb)), 4),
        "contingency_matrix": {"a": a, "b": b, "c": c, "d": d},
        "statistic": round(stat, 4),
        "p_value": p,
    }


def holm(p_values):
    """Holm step-down adjusted p-values (same order as the input)."""
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(m)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p_values[idx]
        running_max = max(running_max, val)
        adjusted[idx] = min(1.0, running_max)
    return adjusted


def main():
    if len(sys.argv) < 2 or not os.path.isdir(sys.argv[1]):
        print("[ERROR] Usage: python mcnemar_test.py <run_dir> [counterpart_run_dir]")
        sys.exit(1)

    run_dir = os.path.abspath(sys.argv[1])
    y, preds = load_run(run_dir)
    print(f"[INFO] {run_dir}: {len(y)} test emails, {len(preds)} models")

    models = {name: p for name, p in preds.items()}
    tag = {name: "" for name in models}

    if len(sys.argv) > 2 and os.path.isdir(sys.argv[2]):
        cdir = os.path.abspath(sys.argv[2])
        cy, cpreds = load_run(cdir)
        if np.array_equal(cy, y):
            suffix_here = "DL" if f"{os.sep}DL{os.sep}" in run_dir else "ML"
            suffix_other = "ML" if suffix_here == "DL" else "DL"
            models = {f"{n} ({suffix_here})": p for n, p in preds.items()}
            models.update({f"{n} ({suffix_other})": p for n, p in cpreds.items()})
            print(f"[INFO] Counterpart run added: {cdir}")
        else:
            print("[WARN] Counterpart run has different test labels (different split); cross-mode pairs skipped")

    results = []
    for (na, pa), (nb, pb) in itertools.combinations(sorted(models.items()), 2):
        results.append(mcnemar(pa, pb, y, na, nb))

    raw = np.array([r["p_value"] for r in results])
    adj = holm(raw)
    for r, pa in zip(results, adj):
        r["p_value_holm"] = float(pa)
        r["p_value_formatted"] = f"{r['p_value']:.4e}" if r["p_value"] < 1e-4 else f"{r['p_value']:.4f}"
        r["p_value_holm_formatted"] = f"{pa:.4e}" if pa < 1e-4 else f"{pa:.4f}"
        r["significant_at_005"] = bool(r["p_value"] < 0.05)          # raw (kept for older scripts)
        r["significant_after_holm"] = bool(pa < 0.05)
        r["conclusion"] = (
            "Significant after Holm correction (p_holm < 0.05)" if r["significant_after_holm"]
            else "No significant difference after Holm correction (p_holm >= 0.05)"
        )

    results.sort(key=lambda r: r["p_value"])
    n_sig_raw = sum(r["significant_at_005"] for r in results)
    n_sig_holm = sum(r["significant_after_holm"] for r in results)
    print(f"[INFO] {len(results)} pairs tested; significant raw: {n_sig_raw}, after Holm: {n_sig_holm}")

    out = os.path.join(run_dir, "mcnemar_test_results.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    plots_dir = os.path.join(REPO_DIR, "thesis_pipeline", "plots")
    os.makedirs(plots_dir, exist_ok=True)
    with open(os.path.join(plots_dir, "mcnemar_test_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"[SUCCESS] Saved {out}")


if __name__ == "__main__":
    main()
