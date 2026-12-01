# AI-agent-orchestrated phishing detection (thesis v3)

Master's thesis project (Dokuz Eylül University, Computer Engineering): an LLM agent writes, runs and repairs the whole
machine-learning and deep-learning pipeline for phishing e-mail detection through MCP tools. v3 re-runs the study under one
fair and reproducible protocol: duplicates removed before the split, validation-based early stopping, an equal Optuna budget for
every tuned model, five seeds and mean ± std reporting. The protocol is in [SPEC.md](SPEC.md), the current state in
[STATUS.md](STATUS.md). v2 is archived under the git tag `thesis-v2-final`.

## What is in the repository
| Path | Purpose |
|---|---|
| `client.js`, `server.js` | Orchestrator (resumable step state) and MCP server with the agent tools and the self-healing loop |
| `prompts/` | The prompts the agent receives (clean, feature, tune, train, eval for ML and DL) and the fixed visualization template |
| `resource_monitor.py` | Time/CPU/RAM sampling of the training process tree |
| `post_training_pipeline.py`, `mcnemar_test.py` | McNemar (all pairs, Holm) and post-training hook |
| `cross_dataset_eval.py` | D1↔D2 generalization with exact-overlap removal, near-duplicate audit and ML metadata sensitivity |
| `generate_thesis_summary.py` | All thesis tables and figures from the four final runs (`compare_ml_dl.py` is a thin wrapper) |
| `ablation_features.py`, `intra_dataset_leakage_audit.py` | Metadata ablation, near-duplicate audit inside a dataset |
| `diagnostics/` | Standalone checks (e.g. BiLSTM epoch-time behavior under power modes) |
| `run_records/` | Small, committed evidence of the four final runs (scripts written by the agent, JSON results, manifests) and the summary tables |

Not in the repository: datasets, models, predictions, plots (`thesis_pipeline/`), API keys.

## Data
Place the two public datasets in `data/` (git-ignored):
- `data/D1_phishing_email.csv`: Chakraborty (2023), 18,650 rows, md5 `8e5c53e1dc4d28d6a6163148c7959d5b`
- `data/D2_phishing_email.csv`: Alam (2024), 82,486 rows, md5 `755efff8c9c0f624a0e8134bd3125775`

The run manifest stores the md5 of the data file that was used.

## Setup
- Node.js (MCP client/server) and Python 3.11 with the packages in `requirements_full.txt` (PyTorch with CUDA for the DL runs; TensorFlow is only used for its tokenizer).
- Copy `.env.example` to `.env` and add your Gemini API key. Never commit `.env`.
- Study hardware: Lenovo Legion laptop, RTX 5070 Laptop GPU (8 GB), 16 physical / 32 logical CPU cores, Windows.

## Running a pipeline
```bash
npm install
node client.js          # choose AutoML (ML) or AutoDL (DL), then the data file
```
Every run gets its own folder `thesis_pipeline/{ML,DL}/runs/run_<D1|D2>_<ML|DL>_<timestamp>/` with the generated scripts, results and a
manifest. If a run is interrupted, `node client.js` offers to resume it. For timing comparisons run on AC power, in Windows performance mode,
with sleep off and nothing else running (SPEC 0.6).

After the four runs exist:
```bash
python cross_dataset_eval.py --d1-ml <run> --d1-dl <run> --d2-ml <run> --d2-dl <run>
python generate_thesis_summary.py        # writes thesis_pipeline/summary/thesis_tables.md
```

## Results
All thesis numbers come from JSON files: [run_records/summary/thesis_tables.md](run_records/summary/thesis_tables.md) (per-dataset ML and DL tables, ranked by test accuracy, mean ± std over 5 seeds; cross-dataset tables) and `run_records/*/`.

## Reproducibility notes
- Seeds 42–46, deterministic cuDNN, TPE sampler with seed 42, md5 of every generated script in the manifest.
- The agent writes the code in every run, so generated code differs slightly between runs. Repeated runs with different generated scripts and power modes gave identical accuracies (differences ≤ 1e-4, SPEC 10.1).
- All deviations and clarifications are listed in SPEC section 10.
- The agent model was `gemini-3.6-flash` for every step. The API quota tier changed during the study (free tier, later prepaid pay-as-you-go for quota); model, prompts and settings did not.
