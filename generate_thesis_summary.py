# -*- coding: utf-8 -*-
"""
Thesis tables and figures (v3). Reads ONLY the final run folders and cross_dataset_results.json.
Every number comes from a JSON file on disk; nothing is typed in by hand.

  python generate_thesis_summary.py                       # the four final runs (DEFAULT_RUNS below)
  python generate_thesis_summary.py --d1-ml <run> --d1-dl <run> --d2-ml <run> --d2-dl <run>

Outputs (thesis_pipeline/summary/):
  thesis_tables.md      all tables, ready to copy into the thesis
  thesis_numbers.json   the same numbers, machine readable
  accuracy_D1.png, accuracy_D2.png

Notes written into the tables:
  * Tables are sorted by mean test accuracy (descriptive). No "best model" marker is printed: the pipelines
    pick ML by test F1 and DL by validation accuracy (different criteria), so all 17 models are listed instead.
    The pipelines' own picks are kept in thesis_numbers.json (best_by_test_f1_descriptive / best_by_val_acc).
  * Time: all timed steps ran in Windows performance mode, plugged in, nothing else running.
  * Host RAM = resident set size (RSS) of the training process tree; GPU memory = peak VRAM. DL CPU% is not
    reported (it depends on thread settings written by the agent).
"""
import os
import sys
import io
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

if hasattr(sys.stdout, 'buffer'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
if hasattr(sys.stderr, 'buffer'):
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RUNS = {
    "D1_ML": "thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_18-42-28",
    "D1_DL": "thesis_pipeline/DL/runs/run_D1_DL_2026-11-29_20-11-28",
    "D2_ML": "thesis_pipeline/ML/runs/run_D2_ML_2026-11-29_02-38-30",
    "D2_DL": "thesis_pipeline/DL/runs/run_D2_DL_2026-11-30_13-19-15",
}
OUT_DIR = os.path.join(ROOT, "thesis_pipeline", "summary")
WARN = []


def load(path):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def warn(msg):
    WARN.append(msg)
    print("[WARN]", msg, flush=True)


def ms(entry, key):
    """(mean, std) of a metric from metrics_mean_std; None if missing."""
    if not isinstance(entry, dict) or key not in entry:
        return None
    v = entry[key]
    if isinstance(v, (list, tuple)) and len(v) >= 2:
        return float(v[0]), float(v[1])
    if isinstance(v, (int, float)):
        return float(v), 0.0
    return None


def find_key(entry, needles):
    for k in entry:
        kl = k.lower()
        if all(n in kl for n in needles):
            return k
    return None


# ------------------------------------------------------------------ DL history (epoch time, epochs trained)
def walk(obj, path, parent, out):
    if isinstance(obj, list) and obj and isinstance(obj[0], dict) and "epoch_time_s" in obj[0]:
        out.append((path, obj, parent))
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            walk(v, path + [str(k)], obj, out)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            walk(v, path + [str(i)], obj, out)


def history_stats(run_dir, model_names):
    hist = load(os.path.join(run_dir, "history.json"))
    res = {}
    if hist is None:
        warn(f"{run_dir}: history.json missing, epoch times omitted")
        return res
    found = []
    walk(hist, [], None, found)
    if not found:
        warn(f"{run_dir}: history.json has no epoch_time_s records")
        return res
    ep_times, ep_counts = {}, {}
    for path, epochs, parent in found:
        model = next((p for p in path if p in model_names), None)
        if model is None and isinstance(parent, dict):
            model = parent.get("model") if parent.get("model") in model_names else None
        if model is None:
            continue
        ep_times.setdefault(model, []).extend(float(e["epoch_time_s"]) for e in epochs if "epoch_time_s" in e)
        n = parent.get("stopping_epoch") if isinstance(parent, dict) and isinstance(parent.get("stopping_epoch"), (int, float)) else len(epochs)
        ep_counts.setdefault(model, []).append(float(n))
    for m in ep_times:
        res[m] = {"epoch_time_s_mean": float(np.mean(ep_times[m])),
                  "epoch_time_s_std": float(np.std(ep_times[m])),
                  "epochs_trained_mean": float(np.mean(ep_counts[m])) if ep_counts.get(m) else None}
    return res


# ------------------------------------------------------------------ one run
def read_run(run_dir, mode):
    sr = load(os.path.join(run_dir, "seed_results.json"))
    if sr is None or "metrics_mean_std" not in sr:
        raise SystemExit(f"[ERROR] {run_dir}: seed_results.json with metrics_mean_std not found")
    mms = sr["metrics_mean_std"]
    rows = {}
    for name, e in mms.items():
        r = {"accuracy": ms(e, "accuracy"), "precision": ms(e, "precision"), "recall": ms(e, "recall"),
             "f1": ms(e, "f1"), "time_s": ms(e, "time_s"),
             "ram_avg_mb": ms(e, "avg_ram_mb"), "ram_max_mb": ms(e, "max_ram_mb")}
        vk = find_key(e, ["vram"])
        r["vram_mb"] = ms(e, vk) if vk else None
        rows[name] = r
    if mode == "DL":
        hs = history_stats(run_dir, set(rows))
        for name in rows:
            rows[name].update(hs.get(name, {}))
    best_val = sr.get("best_model")
    if best_val is None:
        man = load(os.path.join(run_dir, "manifest.json")) or {}
        best_val = man.get("best_model")
    return {"dir": run_dir, "rows": rows, "best_model_recorded": best_val, "seeds": sr.get("seeds")}


# ------------------------------------------------------------------ formatting
def pm(t, scale=1.0, dec=2):
    if t is None:
        return "–"
    return f"{t[0]*scale:.{dec}f} ± {t[1]*scale:.{dec}f}"


def num(x, dec=2):
    return "–" if x is None else f"{x:.{dec}f}"


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def table_ml(run):
    rows = []
    best = max(run["rows"].items(), key=lambda kv: kv[1]["f1"][0] if kv[1]["f1"] else -1)[0]
    for name, r in sorted(run["rows"].items(), key=lambda kv: -(kv[1]["accuracy"][0] if kv[1]["accuracy"] else 0)):
        rows.append([name, pm(r["accuracy"], 100), pm(r["precision"], 100), pm(r["recall"], 100), pm(r["f1"], 100),
                     pm(r["time_s"], 1, 2), pm(r["ram_avg_mb"], 1, 0), pm(r["ram_max_mb"], 1, 0)])
    return (md_table(["Model", "Acc (%)", "Prec (%)", "Rec (%)", "F1 (%)", "Train time (s)", "RAM avg RSS (MB)", "RAM max RSS (MB)"], rows), best)


def table_dl(run):
    rows = []
    best = run["best_model_recorded"]
    for name, r in sorted(run["rows"].items(), key=lambda kv: -(kv[1]["accuracy"][0] if kv[1]["accuracy"] else 0)):
        rows.append([name, pm(r["accuracy"], 100), pm(r["precision"], 100), pm(r["recall"], 100), pm(r["f1"], 100),
                     pm(r["time_s"], 1, 1), num(r.get("epoch_time_s_mean"), 2), num(r.get("epochs_trained_mean"), 1),
                     pm(r["ram_avg_mb"], 1, 0), pm(r["vram_mb"], 1, 0)])
    return md_table(["Model", "Acc (%)", "Prec (%)", "Rec (%)", "F1 (%)", "Train time (s)", "Epoch time (s)", "Epochs trained",
                     "RAM avg RSS (MB)", "Peak VRAM (MB)"], rows)


def table_cross(cross, direction):
    d = cross.get(direction)
    if not d:
        return ""
    sim = d["similarity"]
    head = (f"Target test emails {d['n_target_test']}, exact overlap removed {d['removed_exact_overlap']}, evaluated "
            f"{d['n_evaluated']}; near-duplicates (cos ≥ 0.90): {sim['share_ge_0.90']*100:.2f}%; novel subset n = {sim['n_novel']}.")
    rows = []
    for fam in ("ML", "DL"):
        for name, e in sorted(d[fam].items(), key=lambda kv: -(kv[1]["novel"]["accuracy"] if kv[1]["novel"] else 0)):
            nv, al = e["novel"], e["all"]
            neu = e.get("sensitivity", {}).get("meta_neutral", {}).get("novel") if fam == "ML" else None
            rows.append([fam, name,
                         f"{nv['accuracy']*100:.2f}" if nv else "–", f"{nv['f1']*100:.2f}" if nv else "–",
                         f"{neu['accuracy']*100:.2f}" if neu else ("n/a (text only)" if fam == "DL" else "–"),
                         f"{al['accuracy']*100:.2f}"])
    return head + "\n\n" + md_table(["Family", "Model", "Novel acc (%)", "Novel F1 (%)", "Novel acc, metadata neutral (%)", "All acc (%)"], rows)


def plot_accuracy(tag, ml, dl, path):
    items = [(n, r["accuracy"], "ML") for n, r in ml["rows"].items() if r["accuracy"]] + \
            [(n, r["accuracy"], "DL") for n, r in dl["rows"].items() if r["accuracy"]]
    items.sort(key=lambda x: -x[1][0])
    fig, ax = plt.subplots(figsize=(11, 5))
    colors = {"ML": "#2b5c8f", "DL": "#e07a5f"}
    ax.bar(range(len(items)), [i[1][0] * 100 for i in items], yerr=[i[1][1] * 100 for i in items],
           color=[colors[i[2]] for i in items], capsize=3)
    ax.set_xticks(range(len(items)))
    ax.set_xticklabels([f"{i[0]}\n({i[2]})" for i in items], rotation=45, ha="right", fontsize=8)
    lo = min(i[1][0] for i in items) * 100
    ax.set_ylim(max(0, lo - 2), 100)
    ax.set_ylabel("Test accuracy (%), mean ± std over 5 seeds")
    ax.set_title(f"{tag}: all models")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ignored", nargs="?", help="ignored (kept so the old pipeline hook can still pass a run dir)")
    for k in DEFAULT_RUNS:
        ap.add_argument("--" + k.lower().replace("_", "-"), dest=k, default=DEFAULT_RUNS[k])
    a = ap.parse_args()
    runs = {k: read_run(os.path.join(ROOT, getattr(a, k)) if not os.path.isabs(getattr(a, k)) else getattr(a, k),
                        "ML" if k.endswith("ML") else "DL") for k in DEFAULT_RUNS}

    cross = load(os.path.join(ROOT, "thesis_pipeline", "plots", "cross_dataset_results.json")) or \
        load(os.path.join(ROOT, "run_records", "cross_dataset", "cross_dataset_results.json")) or {}
    if not cross:
        warn("cross_dataset_results.json not found, cross-dataset tables omitted")

    os.makedirs(OUT_DIR, exist_ok=True)
    md = ["# Thesis tables (generated; do not edit by hand)\n",
          "Timed steps: Windows performance mode, plugged in, sleep off, nothing else running. "
          "Values are mean ± population std over 5 seeds (42–46). "
          "Tables are sorted by mean test accuracy, highest first. No model is selected on the test set; "
          "rankings are descriptive.\n"]
    numbers = {"runs": {}, "cross_dataset": cross}
    for d in ("D1", "D2"):
        ml, dl = runs[f"{d}_ML"], runs[f"{d}_DL"]
        t_ml, best_ml = table_ml(ml)
        md += [f"\n## {d} – classical ML\n", f"Run: `{os.path.basename(ml['dir'])}`\n", t_ml + "\n",
               f"\n## {d} – deep learning\n", f"Run: `{os.path.basename(dl['dir'])}`\n", table_dl(dl) + "\n"]
        plot_accuracy(d, ml, dl, os.path.join(OUT_DIR, f"accuracy_{d}.png"))
        numbers["runs"][d] = {"ML": {"dir": ml["dir"], "rows": ml["rows"], "best_by_test_f1_descriptive": best_ml},
                              "DL": {"dir": dl["dir"], "rows": dl["rows"], "best_by_val_acc": dl["best_model_recorded"]}}
        if dl["best_model_recorded"] is None:
            warn(f"{d}/DL: best_model not recorded in seed_results.json or manifest.json")
    if cross:
        md.append("\n## Cross-dataset generalization (novel subset: max cosine similarity < 0.90 to the source training set)\n")
        md.append("Metadata-neutral = the four metadata columns of the ML models replaced by source-train means; "
                  "the DL models use text only. D2's text field contains no URL/HTML/IP signal, so three of the four "
                  "metadata columns are constant 0 in D2.\n")
        for key, title in (("D1_to_D2", "D1 → D2"), ("D2_to_D1", "D2 → D1")):
            md += [f"\n### {title}\n", table_cross(cross, key) + "\n"]
    if WARN:
        md.append("\n## Warnings during generation\n\n" + "\n".join(f"- {w}" for w in WARN) + "\n")

    with open(os.path.join(OUT_DIR, "thesis_tables.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    with open(os.path.join(OUT_DIR, "thesis_numbers.json"), "w", encoding="utf-8") as f:
        json.dump(numbers, f, indent=2, ensure_ascii=False)
    print(f"[SUCCESS] wrote {OUT_DIR}/thesis_tables.md, thesis_numbers.json, accuracy_D1.png, accuracy_D2.png")


if __name__ == "__main__":
    main()
