import os
import sys
import time
import json
import random
import numpy as np
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import optuna

# -----------------------------------------------------------------------------
# WRITE MODULE AUTO_DL_MODELS.PY FIRST
# -----------------------------------------------------------------------------
MODELS_MODULE_CODE = '''import torch
import torch.nn as nn

class LSTMModel(nn.Module):
    def __init__(self, vocab_size=15000, embed_dim=128, units=64, dropout_rate=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, units, batch_first=True)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(units, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.embedding(x)
        _, (h_n, _) = self.lstm(out)
        out = self.dropout(h_n[-1])
        out = self.fc(out)
        return self.sigmoid(out)

class BiLSTMModel(nn.Module):
    def __init__(self, vocab_size=15000, embed_dim=128, units=64, dropout_rate=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, units, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(units * 2, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.embedding(x)
        _, (h_n, _) = self.lstm(out)
        out = torch.cat((h_n[-2], h_n[-1]), dim=1)
        out = self.dropout(out)
        out = self.fc(out)
        return self.sigmoid(out)

class GRUModel(nn.Module):
    def __init__(self, vocab_size=15000, embed_dim=128, units=64, dropout_rate=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(embed_dim, units, batch_first=True)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(units, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.embedding(x)
        _, h_n = self.gru(out)
        out = self.dropout(h_n[-1])
        out = self.fc(out)
        return self.sigmoid(out)

class CNNModel(nn.Module):
    def __init__(self, vocab_size=15000, embed_dim=128, filters=64, kernel_size=5, dropout_rate=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.conv = nn.Conv1d(embed_dim, filters, kernel_size, padding=kernel_size // 2)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(filters, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.embedding(x).transpose(1, 2)
        out = self.relu(self.conv(out))
        out = self.pool(out).squeeze(-1)
        out = self.dropout(out)
        out = self.fc(out)
        return self.sigmoid(out)

class HybridModel(nn.Module):
    def __init__(self, vocab_size=15000, embed_dim=128, filters=64, units=64, dropout_rate=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.conv = nn.Conv1d(embed_dim, filters, kernel_size=5, padding=2)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.fc1 = nn.Linear(filters, units)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(units, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.embedding(x).transpose(1, 2)
        out = self.relu(self.conv(out))
        out = self.pool(out).squeeze(-1)
        out = self.relu(self.fc1(out))
        out = self.dropout(out)
        out = self.fc2(out)
        return self.sigmoid(out)

class TextCNNModel(nn.Module):
    def __init__(self, vocab_size=15000, embed_dim=128, filters=64, dropout_rate=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.conv1 = nn.Conv1d(embed_dim, filters, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(embed_dim, filters, kernel_size=4, padding=2)
        self.conv3 = nn.Conv1d(embed_dim, filters, kernel_size=5, padding=2)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(filters * 3, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        emb = self.embedding(x).transpose(1, 2)
        o1 = self.pool(self.relu(self.conv1(emb))).squeeze(-1)
        o2 = self.pool(self.relu(self.conv2(emb))).squeeze(-1)
        o3 = self.pool(self.relu(self.conv3(emb))).squeeze(-1)
        out = torch.cat([o1, o2, o3], dim=1)
        out = self.dropout(out)
        out = self.fc(out)
        return self.sigmoid(out)

class StackedLSTMModel(nn.Module):
    def __init__(self, vocab_size=15000, embed_dim=128, units=64, dropout_rate=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, units, num_layers=2, batch_first=True, dropout=dropout_rate)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(units, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.embedding(x)
        _, (h_n, _) = self.lstm(out)
        out = self.dropout(h_n[-1])
        out = self.fc(out)
        return self.sigmoid(out)

class CNNLSTMModel(nn.Module):
    def __init__(self, vocab_size=15000, embed_dim=128, filters=64, units=64, dropout_rate=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.conv = nn.Conv1d(embed_dim, filters, kernel_size=5, padding=2)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(2)
        self.lstm = nn.LSTM(filters, units, batch_first=True)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(units, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.embedding(x).transpose(1, 2)
        out = self.pool(self.relu(self.conv(out))).transpose(1, 2)
        _, (h_n, _) = self.lstm(out)
        out = self.dropout(h_n[-1])
        out = self.fc(out)
        return self.sigmoid(out)

class AutoModel(nn.Module):
    def __init__(self, vocab_size=15000, embed_dim=128, units=64, num_heads=4, dropout_rate=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(embed_dim, units, batch_first=True, bidirectional=True)
        self.attn = nn.MultiheadAttention(embed_dim=units*2, num_heads=num_heads, batch_first=True)
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.fc1 = nn.Linear(units * 2, 64)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(64, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.embedding(x)
        gru_out, _ = self.gru(out)
        attn_out, _ = self.attn(gru_out, gru_out, gru_out)
        out = self.pool(attn_out.transpose(1, 2)).squeeze(-1)
        out = self.fc1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        return self.sigmoid(out)
'''

with open('auto_DL_models.py', 'w', encoding='utf-8') as f:
    f.write(MODELS_MODULE_CODE)

# Import definitions directly from auto_DL_models.py
from auto_DL_models import (
    LSTMModel, BiLSTMModel, GRUModel, CNNModel, HybridModel,
    TextCNNModel, StackedLSTMModel, CNNLSTMModel, AutoModel
)

# -----------------------------------------------------------------------------
# REPRODUCIBILITY & DEVICE SETUP
# -----------------------------------------------------------------------------
def set_seed(s=42):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[INFO] Using device: {device} - {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
optuna.logging.set_verbosity(optuna.logging.WARNING)

MODEL_CLASSES = {
    'text_cnn': TextCNNModel,
    'lstm': LSTMModel,
    'bilstm': BiLSTMModel,
    'gru': GRUModel,
    'cnn': CNNModel,
    'hybrid': HybridModel,
    'stacked_lstm': StackedLSTMModel,
    'cnn_lstm': CNNLSTMModel,
    'auto_model': AutoModel
}

def sample_params(model_key, trial):
    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
    params = {'lr': lr}
    if model_key == 'text_cnn':
        params['filters'] = trial.suggest_categorical('filters', [32, 64, 128])
        params['dropout_rate'] = trial.suggest_float('dropout_rate', 0.1, 0.5)
    elif model_key in ['lstm', 'bilstm', 'gru', 'stacked_lstm']:
        params['units'] = trial.suggest_categorical('units', [32, 64, 128])
        params['dropout_rate'] = trial.suggest_float('dropout_rate', 0.1, 0.5)
    elif model_key == 'cnn':
        params['filters'] = trial.suggest_categorical('filters', [32, 64, 128])
        params['kernel_size'] = trial.suggest_categorical('kernel_size', [3, 5])
    elif model_key == 'hybrid':
        params['filters'] = trial.suggest_categorical('filters', [32, 64, 128])
        params['units'] = trial.suggest_categorical('units', [32, 64, 128])
        params['dropout_rate'] = trial.suggest_float('dropout_rate', 0.1, 0.5)
    elif model_key == 'cnn_lstm':
        params['filters'] = trial.suggest_categorical('filters', [32, 64, 128])
        params['units'] = trial.suggest_categorical('units', [32, 64, 128])
    elif model_key == 'auto_model':
        params['units'] = trial.suggest_categorical('units', [32, 64, 128])
        params['num_heads'] = trial.suggest_categorical('num_heads', [2, 4])
        params['dropout_rate'] = trial.suggest_float('dropout_rate', 0.1, 0.5)
    return params

def main():
    start_time_all = time.time()
    set_seed(42)

    x_path = 'C:/TU/deu/tez_v3/thesis_pipeline/DL/runs/run_D2_DL_2026-11-30_13-19-15/X_train.npy'
    y_path = 'C:/TU/deu/tez_v3/thesis_pipeline/DL/runs/run_D2_DL_2026-11-30_13-19-15/y_train.npy'
    best_params_path = 'C:/TU/deu/tez_v3/thesis_pipeline/DL/runs/run_D2_DL_2026-11-30_13-19-15/best_params.json'

    X_raw = np.load(x_path)
    y_raw = np.ravel(np.load(y_path)).astype(int)

    # Subsample 25% stratifying on y_train
    X_sub, _, y_sub, _ = train_test_split(
        X_raw, y_raw, train_size=0.25, stratify=y_raw, random_state=42
    )

    # Split 80% train / 20% validation
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_sub, y_sub, test_size=0.20, stratify=y_sub, random_state=42
    )

    X_tr_t = torch.tensor(X_tr, dtype=torch.long)
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32).unsqueeze(1)
    X_val_t = torch.tensor(X_val, dtype=torch.long)
    y_val_t = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)

    val_dataset = TensorDataset(X_val_t, y_val_t)
    val_loader = DataLoader(val_dataset, batch_size=512, shuffle=False, num_workers=0)

    best_params_dict = {}
    per_model_stats = {}
    total_trials_count = 0
    total_pruned_count = 0

    model_keys = ['text_cnn', 'lstm', 'bilstm', 'gru', 'cnn', 'hybrid', 'stacked_lstm', 'cnn_lstm', 'auto_model']

    for model_key in model_keys:
        model_start_time = time.time()

        def objective(trial):
            set_seed(42)
            params = sample_params(model_key, trial)
            lr = params['lr']
            model_kwargs = {k: v for k, v in params.items() if k != 'lr'}

            model_cls = MODEL_CLASSES[model_key]
            # Check for non-accepted hyperparameters
            import inspect
            sig = inspect.signature(model_cls.__init__)
            for k in model_kwargs:
                if k not in sig.parameters:
                    sys.exit(f"[ERROR] Hyperparameter '{k}' not accepted by class {model_cls.__name__}")

            model = model_cls(**model_kwargs).to(device)
            optimizer = optim.Adam(model.parameters(), lr=lr)
            criterion = nn.BCELoss()

            train_dataset = TensorDataset(X_tr_t, y_tr_t)
            gen = torch.Generator().manual_seed(42)
            train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True, num_workers=0, generator=gen)

            val_acc = 0.0
            for epoch in range(5):
                model.train()
                for inputs, labels in train_loader:
                    inputs, labels = inputs.to(device), labels.to(device)
                    optimizer.zero_grad()
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()

                model.eval()
                correct = 0
                total = 0
                with torch.no_grad():
                    for inputs, labels in val_loader:
                        inputs, labels = inputs.to(device), labels.to(device)
                        outputs = model(inputs)
                        preds = (outputs >= 0.5).float()
                        correct += (preds == labels).sum().item()
                        total += labels.size(0)

                val_acc = correct / total
                trial.report(val_acc, step=epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()

            return val_acc

        pruner = optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=1)
        sampler = optuna.samplers.TPESampler(seed=42)
        study = optuna.create_study(direction='maximize', pruner=pruner, sampler=sampler)
        study.optimize(objective, n_trials=15)

        model_duration = time.time() - model_start_time
        pruned_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
        
        total_trials_count += len(study.trials)
        total_pruned_count += len(pruned_trials)

        best_params_dict[model_key] = study.best_params
        per_model_stats[model_key] = {
            "trials": len(study.trials),
            "pruned": len(pruned_trials),
            "best_val_accuracy": round(float(study.best_value), 4),
            "seconds": round(model_duration, 1)
        }

    # Save best parameters to JSON file
    os.makedirs(os.path.dirname(best_params_path), exist_ok=True)
    with open(best_params_path, 'w', encoding='utf-8') as f:
        json.dump(best_params_dict, f, indent=2)

    total_duration = time.time() - start_time_all
    output_json = {
        "ok": True,
        "optuna_dl_statistics": {
            "total_trials": total_trials_count,
            "pruned_trials": total_pruned_count,
            "optimization_time_seconds": round(total_duration, 1)
        },
        "per_model": per_model_stats
    }

    print("<<<JSON_START>>>")
    print(json.dumps(output_json, indent=2))
    print("<<<JSON_END>>>")

if __name__ == '__main__':
    main()
