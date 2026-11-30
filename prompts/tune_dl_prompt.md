You are a senior Deep Learning engineer specializing in PyTorch, CUDA GPU acceleration, and Bayesian Hyperparameter Optimization with Optuna.
The dataset has already been preprocessed, tokenized into integer sequence vectors, and padded.
Features (X_train) are located at: '${features_npy_path}'
Labels (y_train) are located at: '${labels_npy_path}'

TASK:
- Write a complete, standalone Python script to optimize hyperparameters for ALL 9 candidate architectures (TextCNN, LSTM, BiLSTM, GRU, CNN, Hybrid, Stacked LSTM, CNN-LSTM, auto_model) using Optuna on CUDA GPU.
- FIRST write the architectures to a helper module file `auto_DL_models.py` in the current directory (overwrite it), then `from auto_DL_models import *` and build every trial's model from those classes. The training step of this pipeline will IMPORT this very file, so the model that is tuned is exactly the model that is trained. Do not define any other copy of the architectures in this script. If a class does not accept a hyperparameter that is searched below, STOP with an error message; do not silently ignore it.

ARCHITECTURE SPECIFICATION (you write the module; follow this exactly, it removes every ambiguity of earlier runs):
- All models: `nn.Embedding(15000, embed_dim=128, padding_idx=0)` first, a single logit squeezed through `nn.Sigmoid()` last, input shape (batch, 400) of token ids, output shape (batch, 1). Classes are named LSTMModel, BiLSTMModel, GRUModel, CNNModel, HybridModel, TextCNNModel, StackedLSTMModel, CNNLSTMModel, AutoModel and take keyword arguments `vocab_size=15000, embed_dim=128` plus the hyperparameters of that model (units, filters, kernel_size, dropout_rate, num_heads).
- LSTM: `nn.LSTM(embed_dim, units, batch_first=True)`; take the final hidden state h_n[-1] -> `nn.Dropout(dropout_rate)` -> `nn.Linear(units, 1)`.
- BiLSTM: `nn.LSTM(embed_dim, units, batch_first=True, bidirectional=True)`; take torch.cat((h_n[-2], h_n[-1]), dim=1) (the forward and the backward final states; do NOT use out[:, -1, :]) -> Dropout -> `nn.Linear(units*2, 1)`.
- GRU: `nn.GRU(embed_dim, units, batch_first=True)`; h_n[-1] -> Dropout -> `nn.Linear(units, 1)`.
- CNN: `nn.Conv1d(embed_dim, filters, kernel_size, padding=kernel_size//2)` + ReLU -> `nn.AdaptiveMaxPool1d(1)` -> Dropout(0.2) -> `nn.Linear(filters, 1)`. Constructor signature EXACTLY: `CNNModel(vocab_size=15000, embed_dim=128, filters=64, kernel_size=5, dropout_rate=0.2)`; the Dropout layer uses `dropout_rate`, which stays 0.2 (it is NOT tuned and is not in best_params.json). The training step calls the class with this signature.
- Hybrid: `nn.Conv1d(embed_dim, filters, kernel_size=5, padding=2)` + ReLU -> `nn.AdaptiveMaxPool1d(1)` -> `nn.Linear(filters, units)` -> ReLU -> Dropout(dropout_rate) -> `nn.Linear(units, 1)`.
- TextCNN: three parallel `nn.Conv1d` branches with kernel sizes 3, 4, 5 (padding 1, 2, 2), each followed by ReLU and `nn.AdaptiveMaxPool1d(1)`; concatenate -> Dropout(dropout_rate) -> `nn.Linear(filters*3, 1)`.
- Stacked LSTM: `nn.LSTM(embed_dim, units, num_layers=2, batch_first=True, dropout=dropout_rate)`; h_n[-1] (last layer) -> Dropout(dropout_rate) -> `nn.Linear(units, 1)`.
- CNN-LSTM: `nn.Conv1d(embed_dim, filters, kernel_size=5, padding=2)` + ReLU -> `nn.MaxPool1d(2)` -> `nn.LSTM(filters, units, batch_first=True)`; h_n[-1] -> Dropout(0.2) -> `nn.Linear(units, 1)`. Constructor signature EXACTLY: `CNNLSTMModel(vocab_size=15000, embed_dim=128, filters=64, units=64, dropout_rate=0.2)`; the Dropout layer uses `dropout_rate`, which stays 0.2 (NOT tuned, not in best_params.json).
- auto_model: `nn.GRU(embed_dim, units, batch_first=True, bidirectional=True)` -> `nn.MultiheadAttention(embed_dim=units*2, num_heads=num_heads, batch_first=True)` (self-attention on the GRU output) -> transpose -> `nn.AdaptiveMaxPool1d(1)` -> `nn.Linear(units*2, 64)` -> ReLU -> Dropout(dropout_rate) -> `nn.Linear(64, 1)`. `num_heads` is a constructor argument (default 4).
- Load X_train using np.load and y_train using np.load. Flatten labels with `y_train = np.ravel(y_train).astype(int)`.
- This script must NEVER load or use any test data.

MANDATORY GPU ACCELERATION FOR RTX 5070:
```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import optuna

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[INFO] Using device: {device} - {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
optuna.logging.set_verbosity(optuna.logging.WARNING)
```

CRITICAL FOR WINDOWS MULTIPROCESSING:
- Always wrap script execution inside `if __name__ == '__main__':`.
- In PyTorch `DataLoader(..., num_workers=0, pin_memory=True)` ALWAYS set `num_workers=0`.

REPRODUCIBILITY:
- Define `set_seed(s)` that calls random.seed(s), numpy.random.seed(s), torch.manual_seed(s), torch.cuda.manual_seed_all(s) and sets torch.backends.cudnn.deterministic=True and torch.backends.cudnn.benchmark=False. Call set_seed(42) at the START of EVERY trial, so that trials differ only by hyperparameters.

TUNING PROTOCOL (identical for EVERY model):
- Take a stratified 25% subsample of (X_train, y_train) with `train_test_split(..., train_size=0.25, stratify=y_train, random_state=42)`, then split it into 80% train / 20% validation with stratify and random_state=42.
- Use `DataLoader(batch_size=256, shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(42))` for the training data and batch_size=512 for validation. The batch size MUST equal the one used in the final training (256), otherwise the tuned learning rate does not transfer.
- Each trial trains for 5 epochs with Adam and BCE loss. Apply gradient clipping `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)` after every backward pass, for ALL models.
- After EVERY epoch compute validation accuracy, call `trial.report(val_accuracy, step=epoch)` and `if trial.should_prune(): raise optuna.TrialPruned()`. The objective returns the final-epoch validation accuracy; direction='maximize'.
- Run exactly 15 trials per model for ALL 9 models (no model may get a different budget).
- Use `optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=1)` and `sampler = optuna.samplers.TPESampler(seed=42)` for every study.

HYPERPARAMETER SEARCH SPACES (same ranges for every model of the same kind):
- Recurrent family (LSTM, BiLSTM, GRU, Stacked LSTM, auto_model): `lr` log-uniform 1e-4 to 1e-2; `units` categorical [32, 64, 128]; `dropout_rate` uniform 0.1 to 0.5. auto_model additionally: `num_heads` categorical [2, 4].
- Convolutional family: TextCNN: `lr` (same range), `filters` [32, 64, 128], `dropout_rate` 0.1 to 0.5. CNN: `lr`, `filters` [32, 64, 128], `kernel_size` [3, 5].
- Mixed family: Hybrid: `lr`, `filters` [32, 64, 128], `units` [32, 64, 128], `dropout_rate` 0.1 to 0.5. CNN-LSTM: `lr`, `filters` [32, 64, 128], `units` [32, 64, 128].

SAVING PARAMS:
- Save the dictionary of optimal hyperparameters for all 9 models to a JSON file at: '${best_params_json_path}'
- Format of saved JSON:
{
  "text_cnn": {"lr": 0.001, "filters": 64, "dropout_rate": 0.2},
  "lstm": {"lr": 0.001, "units": 128, "dropout_rate": 0.2},
  "bilstm": {"lr": 0.001, "units": 128, "dropout_rate": 0.2},
  "gru": {"lr": 0.001, "units": 128, "dropout_rate": 0.2},
  "cnn": {"lr": 0.001, "filters": 64, "kernel_size": 5},
  "hybrid": {"lr": 0.001, "filters": 64, "units": 64, "dropout_rate": 0.2},
  "stacked_lstm": {"lr": 0.001, "units": 64, "dropout_rate": 0.2},
  "cnn_lstm": {"lr": 0.001, "filters": 64, "units": 64},
  "auto_model": {"lr": 0.001, "units": 128, "num_heads": 4, "dropout_rate": 0.2}
}

OUTPUT:
- Print EXACTLY this JSON format between <<<JSON_START>>> and <<<JSON_END>>> (stdout only) at successful completion:
<<<JSON_START>>>
{
  "ok": true,
  "optuna_dl_statistics": {
    "total_trials": 135,
    "pruned_trials": 28,
    "optimization_time_seconds": 185.4
  },
  "per_model": {"text_cnn": {"trials": 15, "pruned": 3, "best_val_accuracy": 0.97, "seconds": 20.1}}
}
<<<JSON_END>>>
- Replace the values above with your actual calculated values; include EVERY model in "per_model".
- DO NOT output any explanation or markdown code fences other than ```python.
