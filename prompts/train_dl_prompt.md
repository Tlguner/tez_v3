You are an expert deep learning engineer using PyTorch and CUDA GPU acceleration.
The dataset has already been preprocessed, tokenized, and padded.
Features are located at:
- Train: '${features_npy_path}'
- Test: '${test_features_path}'
Labels are located at:
- Train: '${labels_npy_path}'
- Test: '${test_labels_path}'
Tokenizer is saved at: '${vectorizer_pkl_path}'
Best hyperparameters are saved as a JSON file at: '${best_params_json_path}'

TASK:
- Write a Python script using **PyTorch** with CUDA to train 9 deep learning models (lstm, bilstm, gru, cnn, hybrid, text_cnn, stacked_lstm, cnn_lstm, auto_model) with the pre-tuned hyperparameters, once for EACH seed in SEEDS = [42, 43, 44, 45, 46].

MANDATORY GPU ACCELERATION FOR RTX 5070:
```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[INFO] Using device: {device} - {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
```

CRITICAL FOR WINDOWS MULTIPROCESSING:
- Always wrap script execution inside `if __name__ == '__main__':`.
- In `DataLoader(..., num_workers=0, pin_memory=True)` ALWAYS set `num_workers=0`.

ARCHITECTURES (WRITTEN BY THE TUNING STEP OF THIS RUN, IMPORT THEM):
- The tuning script of this run already wrote the architectures to `auto_DL_models.py` in the current directory. IMPORT them: `from auto_DL_models import LSTMModel, BiLSTMModel, GRUModel, CNNModel, HybridModel, TextCNNModel, StackedLSTMModel, CNNLSTMModel, AutoModel`.
- If the file does not exist or a class is missing, STOP with an error. Do NOT rewrite or redefine the classes here: the tuned model and the trained model must be identical. Compute the MD5 of the file and report it in the output JSON. Copy the file into '${models_dir}' with `shutil.copy` so that evaluation scripts can find it.
- Constructors (always vocab_size=15000, embed_dim=128): LSTMModel/BiLSTMModel/GRUModel/StackedLSTMModel(units, dropout_rate); CNNModel(filters, kernel_size, dropout_rate=0.2); HybridModel(filters, units, dropout_rate); TextCNNModel(filters, dropout_rate); CNNLSTMModel(filters, units, dropout_rate=0.2); AutoModel(units, dropout_rate, num_heads). Read each model's parameters from '${best_params_json_path}' (keys: lstm, bilstm, gru, cnn, hybrid, text_cnn, stacked_lstm, cnn_lstm, auto_model). If a file or key is missing, or a class does not accept a parameter, STOP with an error. No defaults.

DATA:
- Load X_train, X_test, y_train, y_test with `np.load`; `np.ravel` the labels.
- Load the validation positions from `os.path.join(os.path.dirname('${features_npy_path}'), 'val_idx.npy')`. They are positions INSIDE X_train. The model is fitted on all other training rows; the validation rows are used only for early stopping.
- Tensors: inputs torch.long, labels torch.float32 with shape (N, 1). `DataLoader(batch_size=256, shuffle=True, num_workers=0, generator=g)` where `g = torch.Generator().manual_seed(seed)`.

REPRODUCIBILITY:
- Define `set_seed(s)`: random.seed(s), numpy.random.seed(s), torch.manual_seed(s), torch.cuda.manual_seed_all(s), torch.backends.cudnn.deterministic=True, torch.backends.cudnn.benchmark=False. Call it at the START of every (model, seed) run, before the model is created.

TRAINING (identical for EVERY model and seed):
- Optimizer `torch.optim.Adam(model.parameters(), lr=<tuned lr>)`; loss `nn.BCELoss()` (the models end in a sigmoid).
- After every backward pass apply `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)`.
- Train for at most 10 epochs. After every epoch compute the validation loss and validation accuracy. EARLY STOPPING uses the VALIDATION loss with patience 3; keep a copy of the weights of the epoch with the lowest validation loss and restore them at the end. The training loss must NOT be used for stopping.
- Record per epoch: train loss, validation loss, validation accuracy. Record the best epoch and the stopping epoch.

RESOURCE MONITORING (MANDATORY):
- WARM-UP AND CLEANUP RULE (the first v3 D1 run showed RAM rising from 1.6 GB to 3.8 GB across models because CUDA/cuDNN libraries load lazily inside the first measured run): BEFORE the model loop, instantiate every one of the 9 architectures with its tuned parameters once, run THREE training iterations (forward, backward, optimizer step) on batches of 256 training rows and ONE evaluation pass (`model.eval()`, `torch.no_grad()`) on a batch of 512 validation rows on the GPU, so that the cuDNN kernels for training AND evaluation shapes are already initialised before the first measured run (a bidirectional LSTM showed seed-42 times 2-3 times longer than its other seeds), then `del` the model and optimizer, call `gc.collect()` and `torch.cuda.empty_cache()`. This warm-up is not timed or measured and must not use the test set. After EVERY (model, seed) run also `del model, optimizer`, `gc.collect()`, `torch.cuda.empty_cache()` (after the predictions and the model files are saved).
- `from resource_monitor import ResourceMonitor`. For EVERY (model, seed) run: `monitor = ResourceMonitor()`, `monitor.start()` before training, `metrics = monitor.stop()` after training (stop() returns the dictionary; do NOT call get_metrics()). `stop()` returns exactly these keys: `avg_cpu_percent`, `max_cpu_percent`, `avg_ram_mb`, `max_ram_mb`, `avg_ram_private_mb`, `max_ram_private_mb`; store ALL of them unchanged in every per-seed entry of `seed_results.json` and in the printed "metrics" (never drop the two `*_private_mb` keys). Measure `time_s` of training. Call `torch.cuda.reset_peak_memory_stats()` before training and record `peak_vram_mb = torch.cuda.max_memory_allocated()/1024**2` after training. `ResourceMonitor.stop()` does NOT return the elapsed time: measure `time_s` yourself with `t0 = time.perf_counter()` right before the fit/training and `time_s = round(time.perf_counter() - t0, 4)` right after it (fit/training only, not prediction). Never write 0.0 as a placeholder; `time_s` must be the real measured value. Fast models can finish before the monitor takes its first sample; that is acceptable, do not fake CPU/RAM values.

EVALUATION (test set, after training, for every (model, seed)):
- Use `model.eval()` and `torch.no_grad()` and process the test set in batches of 512 (never one big forward pass). `proba` = the model output, `pred = (proba >= 0.5)`. Compute accuracy, precision, recall, f1 with sklearn.
- Let run_dir = os.path.dirname('${models_dir}'). Save `pred` (int8) and `proba` (float32) to `run_dir/predictions/<model_name>_seed<seed>.npz` (create the directory).
- `run_dir/history.json` must have EXACTLY this structure (the visualisation step reads it): `{"<model_name>": {"seed_42": {"best_epoch": 3, "stopping_epoch": 6, "epochs": [{"epoch": 1, "train_loss": 0.0, "val_loss": 0.0, "val_accuracy": 0.0, "epoch_time_s": 0.0}, ...]}, "seed_43": {...}}}` (`best_epoch` = epoch with the lowest validation loss, 1-based; `epochs` lists every epoch that was run; `epoch_time_s` = wall-clock seconds of that epoch (training loop plus validation) measured with `time.perf_counter()`).
- Save the per-epoch records of all runs to `run_dir/history.json` and all per-seed metrics, with the mean and population standard deviation (numpy std, ddof=0) over the five seeds, to `run_dir/seed_results.json`. The file must have EXACTLY this structure: `{"seeds": [42, 43, 44, 45, 46], "models": {"<model_name>": [{"seed": 42, "accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "time_s": 0.0}, ...one entry per seed...]}, "metrics_mean_std": {"<model_name>": {"accuracy": [mean, std], "precision": [mean, std], "recall": [mean, std], "f1": [mean, std], "time_s": [mean, std]}}, "best_model": "<model_name>"}` (`best_model` is the same model that is printed as "best_model" at the end: highest mean VALIDATION accuracy at its best epoch) (other measured keys such as CPU/RAM/VRAM may be added inside the same dictionaries).

SAVING MODELS (only the seed-42 run of each model):
- Create '${models_dir}' if missing. Save `torch.save(model, '${models_dir}/<model_name>.h5')` (whole object; other scripts load it with the fixed module) AND `torch.save(model.state_dict(), '${models_dir}/<model_name>_state.pt')`.

OUTPUT:
- At successful end print EXACTLY this JSON between <<<JSON_START>>> and <<<JSON_END>>> (stdout only). "metrics" holds the seed-42 values (other scripts read it); "metrics_mean_std" holds mean and standard deviation over the five seeds. "best_model" is the model with the highest mean VALIDATION accuracy at its best epoch (it is not chosen from test results). Include `peak_vram_mb` in every metrics entry and `stopping_epochs` (per seed) per model.
- "model_descriptions": for every model one string that is GENERATED BY CODE from the instantiated model, never typed by hand: iterate `model.named_children()` and write `<attribute name>: <layer class>` and, where present, the real sizes (`Conv1d` out_channels and kernel_size, recurrent hidden_size / num_layers / bidirectional, `Linear` in/out features, `MultiheadAttention` num_heads, Dropout p), followed by the tuned hyperparameters from the JSON. A hand-written description that disagrees with the real architecture is an error (an earlier run described the Hybrid model as Conv1D -> LSTM although it is Conv1D -> Dense). For auto_model add 1-2 sentences on why this architecture suits phishing email detection.
<<<JSON_START>>>
{
  "ok": true,
  "seeds": [42, 43, 44, 45, 46],
  "architecture_module_md5": "<md5 of auto_DL_models.py>",
  "models_trained": ["lstm", "bilstm", "gru", "cnn", "hybrid", "text_cnn", "stacked_lstm", "cnn_lstm", "auto_model"],
  "best_model": "text_cnn",
  "model_descriptions": {"lstm": "embedding: Embedding(15000, 128) -> lstm: LSTM(hidden=64, layers=1) -> dropout: Dropout(p=0.2) -> fc: Linear(64, 1) -> sigmoid | lr=0.001"},
  "metrics": {
    "lstm": {"accuracy": 0.95, "precision": 0.94, "recall": 0.95, "f1": 0.94, "time_s": 4.1, "avg_cpu_percent": 15.2, "max_cpu_percent": 35.5, "avg_ram_mb": 220.4, "max_ram_mb": 280.1, "avg_ram_private_mb": 205.0, "max_ram_private_mb": 260.0, "peak_vram_mb": 900.0}
  },
  "metrics_mean_std": {
    "lstm": {"accuracy": [0.95, 0.002], "f1": [0.94, 0.002], "time_s": [4.2, 0.3]}
  },
  "stopping_epochs": {"lstm": {"42": 6, "43": 7, "44": 6, "45": 8, "46": 6}}
}
<<<JSON_END>>>
- Include EVERY model in all dictionaries; replace the example values with the real ones.
- DO NOT output any explanation or markdown code fences other than ```python.
