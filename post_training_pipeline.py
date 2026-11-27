# -*- coding: utf-8 -*-
"""
Post-Training Evaluation & Thesis Metrics Suite
Automatically triggered after any ML or DL pipeline run completes.
Executes:
1. (cross-dataset evaluation is run separately, see cross_dataset_eval.py)
2. McNemar Statistical Significance Testing
3. Thesis Summary & Comparison Aggregation
(v3: the five-seed evaluation is done by the training step itself, so multiple_seed_eval.py is no longer run.)

Saves ALL outputs directly into the current run directory (runDir) and latest directory.
"""

import os
import sys
import json
import io
import shutil
import subprocess

# Force UTF-8 encoding for Windows terminal
if hasattr(sys.stdout, 'buffer'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
if hasattr(sys.stderr, 'buffer'):
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

py_cmd = sys.executable

FAILED_STEPS = []

def run_cmd(cmd_list, required=True):
    """Runs a step. A failed REQUIRED step is recorded and the suite exits with an error at the end,
    so a half-finished evaluation can never look like a successful one."""
    try:
        res = subprocess.run(cmd_list, check=True, capture_output=True, text=True, encoding='utf-8')
        print(res.stdout)
    except subprocess.CalledProcessError as e:
        print(f"[{'ERROR' if required else 'WARN'}] Step failed: {e.cmd}\n{e.stdout}\n{e.stderr}")
        if required:
            FAILED_STEPS.append(" ".join(str(c) for c in e.cmd))

def main():
    target_run_dir = sys.argv[1] if len(sys.argv) > 1 else None
    mode = sys.argv[2] if len(sys.argv) > 2 else "ML"
    
    print(f"\n=======================================================")
    print(f"🚀 [POST-TRAINING SUITE] Starting Thesis Evaluation for Mode: {mode}")
    if target_run_dir:
        print(f"📂 Run Directory: {target_run_dir}")
    print(f"=======================================================\n")
    
    # 1. Cross-dataset evaluation needs all four runs (D1-ML, D1-DL, D2-ML, D2-DL), so it is NOT part of the
    #    per-run suite. Run it once by hand after the four runs are finished:
    #    python cross_dataset_eval.py --d1-ml <run> --d1-dl <run> --d2-ml <run> --d2-dl <run>
    print("ℹ️ [1/3] Cross-dataset evaluation is run separately (cross_dataset_eval.py with the four run folders).")

    # 2. Run McNemar Statistical Significance Test
    print("\n📌 [2/3] Running McNemar Statistical Significance Test (all pairs, Holm)...")
    cmd_mcnemar = [py_cmd, "mcnemar_test.py"]
    if target_run_dir:
        cmd_mcnemar.append(target_run_dir)
    run_cmd(cmd_mcnemar)
    
    # 4. Generate Master Summary & Plot
    print("\n📌 [3/3] Generating Master Thesis Summary & Comparison Charts...")
    cmd_summary = [py_cmd, "generate_thesis_summary.py"]
    if target_run_dir:
        cmd_summary.append(target_run_dir)
    # TODO v3: generate_thesis_summary.py still assumes that BOTH an ML and a DL run exist (it writes into
    # thesis_pipeline/DL/latest). It will be rewritten once the runs exist; until then a failure is only a warning.
    run_cmd(cmd_summary, required=False)

    # If specific run_dir is provided, sync all generated artifacts into it
    plots_dir = "thesis_pipeline/plots"
    if target_run_dir and os.path.exists(target_run_dir):
        print(f"\n📁 Copying all evaluation artifacts into run directory: {target_run_dir}...")
        artifacts = [
            "cross_dataset_results.json",
            "mcnemar_test_results.json",
            "distilbert_baseline_results.json",
            "complete_thesis_summary.json",
            "external_vs_autonomous_comparison.png"
        ]
        for art in artifacts:
            src = os.path.join(plots_dir, art)
            if os.path.exists(src):
                shutil.copy(src, os.path.join(target_run_dir, art))
                print(f"  -> Synced: {art}")

    if FAILED_STEPS:
        print("\n❌ [POST-TRAINING SUITE FAILED] Required steps failed:")
        for s in FAILED_STEPS:
            print(f"   - {s}")
        sys.exit(1)
    print("\n✅ [POST-TRAINING SUITE COMPLETE] All evaluation metrics & plots updated!\n")

if __name__ == "__main__":
    main()
