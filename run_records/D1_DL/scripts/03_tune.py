import inspect
import json
import os
import random
import sys
import time
import numpy as np
import optuna
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# Write helper module file auto_DL_models.py in current directory
auto_dl_models_code = """import torch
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
        emb = self.embedding(x)
        _, (h_n, _) = self.lstm(emb)
        out = self.dropout(h_n[-1])
        out = self.fc(out)
        return self.sigmoid(out)

class BiLSTMModel(nn.Module):
    def __init__(self, vocab_size=15000, embed_dim=128, units=64, dropout_rate=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.bilstm = nn.LSTM(embed_dim, units, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(units * 2, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        emb = self.embedding(x)
        _, (h_n, _) = self.bilstm(emb)
        h_cat = torch.cat((h_n[-2], h_n[-1]), dim=1)
        out = self.dropout(h_cat)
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
        emb = self.embedding(x)
        _, h_n = self.gru(emb)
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
        emb = self.embedding(x).transpose(1, 2)
        c = self.relu(self.conv(emb))
        p = self.pool(c).squeeze(-1)
        out = self.dropout(p)
        out = self.fc(out)
        return self.sigmoid(out)

class HybridModel(nn.Module):
    def __init__(self, vocab_size=15000, embed_dim=128, filters=64, units=64, dropout_rate=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.conv = nn.Conv1d(embed_dim, filters, kernel_size=5, padding=2)
        self.relu1 = nn.ReLU()
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.fc1 = nn.Linear(filters, units)
        self.relu2 = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(units, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        emb = self.embedding(x).transpose(1, 2)
        c = self.relu1(self.conv(emb))
        p = self.pool(c).squeeze(-1)
        h = self.relu2(self.fc1(p))
        out = self.dropout(h)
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
        c1 = self.pool(self.relu(self.conv1(emb))).squeeze(-1)
        c2 = self.pool(self.relu(self.conv2(emb))).squeeze(-1)
        c3 = self.pool(self.relu(self.conv3(emb))).squeeze(-1)
        cat = torch.cat([c1, c2, c3], dim=1)
        out = self.dropout(cat)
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
        emb = self.embedding(x)
        _, (h_n, _) = self.lstm(emb)
        out = self.dropout(h_n[-1])
        out = self.fc(out)
        return self.sigmoid(out)

class CNNLSTMModel(nn.Module):
    def __init__(self, vocab_size=15000, embed_dim=128, filters=64, units=64, dropout_rate=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.conv = nn.Conv1d(embed_dim, filters, kernel_size=5, padding=2)
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool1d(2)
        self.lstm = nn.LSTM(filters, units, batch_first=True)
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(units, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        emb = self.embedding(x).transpose(1, 2)
        c = self.relu(self.conv(emb))
        p = self.maxpool(c).transpose(1, 2)
        _, (h_n, _) = self.lstm(p)
        out = self.dropout(h_n[-1])
        out = self.fc(out)
        return self.sigmoid(out)

class AutoModel(nn.Module):
    def __init__(self, vocab_size=15000, embed_dim=128, units=64, num_heads=4, dropout_rate=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(embed_dim, units, batch_first=True, bidirectional=True)
        self.attn = nn.MultiheadAttention(embed_dim=units * 2, num_heads=num_heads, batch_first=True)
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.fc1 = nn.Linear(units * 2, 64)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(64, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        emb = self.embedding(x)
        gru_out, _ = self.gru(emb)
        attn_out, _ = self.attn(gru_out, gru_out, gru_out)
        attn_t = attn_out.transpose(1, 2)
        p = self.pool(attn_t).squeeze(-1)
        h = self.relu(self.fc1(p))
        out = self.dropout(h)
        out = self.fc2(out)
        return self.sigmoid(out)
"""

with open("auto_DL_models.py", "w", encoding="utf-8") as f:
    f.write(auto_dl_models_code)

from auto_DL_models import *

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(
    f"[INFO] Using device: {device} - {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}"
)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def check_hyperparams_accepted(model_class, model_kwargs):
    sig = inspect.signature(model_class.__init__)
    valid_params = sig.parameters.keys()
    for param_name in model_kwargs.keys():
        if param_name not in valid_params:
            raise ValueError(
                f"[ERROR] Class '{model_class.__name__}' does not accept hyperparameter '{param_name}'!"
            )


MODEL_CLASSES = {
    "text_cnn": TextCNNModel,
    "lstm": LSTMModel,
    "bilstm": BiLSTMModel,
    "gru": GRUModel,
    "cnn": CNNModel,
    "hybrid": HybridModel,
    "stacked_lstm": StackedLSTMModel,
    "cnn_lstm": CNNLSTMModel,
    "auto_model": AutoModel,
}


def sample_hyperparameters(trial, model_key):
    if model_key == "text_cnn":
        lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
        filters = trial.suggest_categorical("filters", [32, 64, 128])
        dropout_rate = trial.suggest_float("dropout_rate", 0.1, 0.5)
        kwargs = {"filters": filters, "dropout_rate": dropout_rate}
    elif model_key == "lstm":
        lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
        units = trial.suggest_categorical("units", [32, 64, 128])
        dropout_rate = trial.suggest_float("dropout_rate", 0.1, 0.5)
        kwargs = {"units": units, "dropout_rate": dropout_rate}
    elif model_key == "bilstm":
        lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
        units = trial.suggest_categorical("units", [32, 64, 128])
        dropout_rate = trial.suggest_float("dropout_rate", 0.1, 0.5)
        kwargs = {"units": units, "dropout_rate": dropout_rate}
    elif model_key == "gru":
        lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
        units = trial.suggest_categorical("units", [32, 64, 128])
        dropout_rate = trial.suggest_float("dropout_rate", 0.1, 0.5)
        kwargs = {"units": units, "dropout_rate": dropout_rate}
    elif model_key == "cnn":
        lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
        filters = trial.suggest_categorical("filters", [32, 64, 128])
        kernel_size = trial.suggest_categorical("kernel_size", [3, 5])
        kwargs = {"filters": filters, "kernel_size": kernel_size}
    elif model_key == "hybrid":
        lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
        filters = trial.suggest_categorical("filters", [32, 64, 128])
        units = trial.suggest_categorical("units", [32, 64, 128])
        dropout_rate = trial.suggest_float("dropout_rate", 0.1, 0.5)
        kwargs = {
            "filters": filters,
            "units": units,
            "dropout_rate": dropout_rate,
        }
    elif model_key == "stacked_lstm":
        lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
        units = trial.suggest_categorical("units", [32, 64, 128])
        dropout_rate = trial.suggest_float("dropout_rate", 0.1, 0.5)
        kwargs = {"units": units, "dropout_rate": dropout_rate}
    elif model_key == "cnn_lstm":
        lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
        filters = trial.suggest_categorical("filters", [32, 64, 128])
        units = trial.suggest_categorical("units", [32, 64, 128])
        kwargs = {"filters": filters, "units": units}
    elif model_key == "auto_model":
        lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
        units = trial.suggest_categorical("units", [32, 64, 128])
        num_heads = trial.suggest_categorical("num_heads", [2, 4])
        dropout_rate = trial.suggest_float("dropout_rate", 0.1, 0.5)
        kwargs = {
            "units": units,
            "num_heads": num_heads,
            "dropout_rate": dropout_rate,
        }
    else:
        raise ValueError(f"Unknown model key: {model_key}")
    return lr, kwargs


if __name__ == "__main__":
    total_start_time = time.time()

    data_dir = (
        "C:/TU/deu/tez_v3/thesis_pipeline/DL/runs/run_D1_DL_2026-11-29_20-11-28"
    )
    X_train_path = os.path.join(data_dir, "X_train.npy")
    y_train_path = os.path.join(data_dir, "y_train.npy")

    X_train = np.load(X_train_path)
    y_train = np.load(y_train_path)
    y_train = np.ravel(y_train).astype(int)

    # 25% subsample
    X_sub, _, y_sub, _ = train_test_split(
        X_train, y_train, train_size=0.25, stratify=y_train, random_state=42
    )

    # 80/20 train/validation split
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_sub, y_sub, test_size=0.20, stratify=y_sub, random_state=42
    )

    # Convert to PyTorch Tensors
    X_tr_tensor = torch.tensor(X_tr, dtype=torch.long)
    y_tr_tensor = torch.tensor(y_tr, dtype=torch.float32).unsqueeze(1)
    X_val_tensor = torch.tensor(X_val, dtype=torch.long)
    y_val_tensor = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)

    train_dataset = TensorDataset(X_tr_tensor, y_tr_tensor)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)

    val_loader = DataLoader(
        val_dataset, batch_size=512, shuffle=False, num_workers=0
    )

    best_params_result = {}
    per_model_stats = {}
    total_trials_count = 0
    total_pruned_count = 0

    model_order = [
        "text_cnn",
        "lstm",
        "bilstm",
        "gru",
        "cnn",
        "hybrid",
        "stacked_lstm",
        "cnn_lstm",
        "auto_model",
    ]

    for model_key in model_order:
        model_start_time = time.time()
        model_class = MODEL_CLASSES[model_key]

        def create_objective(m_key, m_cls):
            def objective(trial):
                set_seed(42)

                lr, model_kwargs = sample_hyperparameters(trial, m_key)
                check_hyperparams_accepted(m_cls, model_kwargs)

                model = m_cls(
                    vocab_size=15000, embed_dim=128, **model_kwargs
                ).to(device)

                criterion = nn.BCELoss()
                optimizer = optim.Adam(model.parameters(), lr=lr)

                train_loader = DataLoader(
                    train_dataset,
                    batch_size=256,
                    shuffle=True,
                    num_workers=0,
                    generator=torch.Generator().manual_seed(42),
                    pin_memory=True if torch.cuda.is_available() else False,
                )

                val_accuracy = 0.0
                for epoch in range(5):
                    model.train()
                    for bx, by in train_loader:
                        bx, by = bx.to(device), by.to(device)
                        optimizer.zero_grad()
                        out = model(bx)
                        loss = criterion(out, by)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(), max_norm=1.0
                        )
                        optimizer.step()

                    model.eval()
                    correct = 0
                    total = 0
                    with torch.no_grad():
                        for bx, by in val_loader:
                            bx, by = bx.to(device), by.to(device)
                            out = model(bx)
                            preds = (out >= 0.5).float()
                            correct += (preds == by).sum().item()
                            total += by.size(0)

                    val_accuracy = correct / total
                    trial.report(val_accuracy, step=epoch)

                    if trial.should_prune():
                        raise optuna.TrialPruned()

                return val_accuracy

            return objective

        pruner = optuna.pruners.MedianPruner(
            n_startup_trials=3, n_warmup_steps=1
        )
        sampler = optuna.samplers.TPESampler(seed=42)
        study = optuna.create_study(
            direction="maximize", pruner=pruner, sampler=sampler
        )

        study.optimize(create_objective(model_key, model_class), n_trials=15)

        model_duration = time.time() - model_start_time

        pruned_trials_in_study = len(
            [
                t
                for t in study.trials
                if t.state == optuna.trial.TrialState.PRUNED
            ]
        )
        total_trials_in_study = len(study.trials)

        best_params_result[model_key] = study.best_params
        best_val_acc = study.best_value

        per_model_stats[model_key] = {
            "trials": total_trials_in_study,
            "pruned": pruned_trials_in_study,
            "best_val_accuracy": round(best_val_acc, 4),
            "seconds": round(model_duration, 1),
        }

        total_trials_count += total_trials_in_study
        total_pruned_count += pruned_trials_in_study

    total_optimization_time = time.time() - total_start_time

    # Save best parameters to JSON file
    save_path = os.path.join(data_dir, "best_params.json")
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(best_params_result, f, indent=2)

    output_summary = {
        "ok": True,
        "optuna_dl_statistics": {
            "total_trials": total_trials_count,
            "pruned_trials": total_pruned_count,
            "optimization_time_seconds": round(total_optimization_time, 1),
        },
        "per_model": per_model_stats,
    }

    print("<<<JSON_START>>>")
    print(json.dumps(output_summary, indent=2))
    print("<<<JSON_END>>>")
