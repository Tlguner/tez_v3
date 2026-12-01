import os
import sys
import gc
import json
import time
import math
import hashlib
import shutil
import random
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Dynamic import of resource monitor
from resource_monitor import ResourceMonitor

# MANDATORY GPU ACCELERATION
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[INFO] Using device: {device} - {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

# Define Paths
BASE_DIR = 'C:/TU/deu/tez_v3/thesis_pipeline/DL/runs/run_D1_DL_2026-11-29_20-11-28'
X_TRAIN_PATH = os.path.join(BASE_DIR, 'X_train.npy')
X_TEST_PATH = os.path.join(BASE_DIR, 'X_test.npy')
Y_TRAIN_PATH = os.path.join(BASE_DIR, 'y_train.npy')
Y_TEST_PATH = os.path.join(BASE_DIR, 'y_test.npy')
VAL_IDX_PATH = os.path.join(BASE_DIR, 'val_idx.npy')
TOKENIZER_PATH = os.path.join(BASE_DIR, 'vectorizer.pkl')
PARAMS_PATH = os.path.join(BASE_DIR, 'best_params.json')

MODELS_DIR = os.path.join(BASE_DIR, 'models')
PRED_DIR = os.path.join(BASE_DIR, 'predictions')
HISTORY_PATH = os.path.join(BASE_DIR, 'history.json')
SEED_RESULTS_PATH = os.path.join(BASE_DIR, 'seed_results.json')

SEEDS = [42, 43, 44, 45, 46]
MODEL_KEYS = ['lstm', 'bilstm', 'gru', 'cnn', 'hybrid', 'text_cnn', 'stacked_lstm', 'cnn_lstm', 'auto_model']

# 1. Verify auto_DL_models.py existence and dynamic import
AUTO_MODELS_SRC = 'auto_DL_models.py'
if not os.path.exists(AUTO_MODELS_SRC):
    print(f"[ERROR] Required model file '{AUTO_MODELS_SRC}' not found.")
    sys.exit(1)

with open(AUTO_MODELS_SRC, 'rb') as f:
    auto_models_md5 = hashlib.md5(f.read()).hexdigest()

try:
    from auto_DL_models import (
        LSTMModel, BiLSTMModel, GRUModel, CNNModel, HybridModel,
        TextCNNModel, StackedLSTMModel, CNNLSTMModel, AutoModel
    )
except ImportError as e:
    print(f"[ERROR] Failed to import model classes from auto_DL_models.py: {e}")
    sys.exit(1)

# Copy auto_DL_models.py to models directory for self-contained run
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PRED_DIR, exist_ok=True)
shutil.copy(AUTO_MODELS_SRC, os.path.join(MODELS_DIR, AUTO_MODELS_SRC))


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_params():
    if not os.path.exists(PARAMS_PATH):
        print(f"[ERROR] Hyperparameter file missing: {PARAMS_PATH}")
        sys.exit(1)
    with open(PARAMS_PATH, 'r') as f:
        params = json.load(f)
    for k in MODEL_KEYS:
        if k not in params:
            print(f"[ERROR] Missing hyperparameter key '{k}' in {PARAMS_PATH}")
            sys.exit(1)
    return params


MODEL_CLASS_MAP = {
    'lstm': LSTMModel,
    'bilstm': BiLSTMModel,
    'gru': GRUModel,
    'cnn': CNNModel,
    'hybrid': HybridModel,
    'text_cnn': TextCNNModel,
    'stacked_lstm': StackedLSTMModel,
    'cnn_lstm': CNNLSTMModel,
    'auto_model': AutoModel
}


def instantiate_model(model_key, tuned_params):
    cls = MODEL_CLASS_MAP[model_key]
    # Fixed parameters
    kwargs = {'vocab_size': 15000, 'embed_dim': 128}

    # Add tuned parameters dynamically based on model signature requirements
    if model_key in ['lstm', 'bilstm', 'gru', 'stacked_lstm']:
        kwargs['units'] = int(tuned_params['units'])
        kwargs['dropout_rate'] = float(tuned_params['dropout_rate'])
    elif model_key == 'cnn':
        kwargs['filters'] = int(tuned_params['filters'])
        kwargs['kernel_size'] = int(tuned_params['kernel_size'])
        if 'dropout_rate' in tuned_params:
            kwargs['dropout_rate'] = float(tuned_params['dropout_rate'])
    elif model_key == 'hybrid':
        kwargs['filters'] = int(tuned_params['filters'])
        kwargs['units'] = int(tuned_params['units'])
        kwargs['dropout_rate'] = float(tuned_params['dropout_rate'])
    elif model_key == 'text_cnn':
        kwargs['filters'] = int(tuned_params['filters'])
        kwargs['dropout_rate'] = float(tuned_params['dropout_rate'])
    elif model_key == 'cnn_lstm':
        kwargs['filters'] = int(tuned_params['filters'])
        kwargs['units'] = int(tuned_params['units'])
        if 'dropout_rate' in tuned_params:
            kwargs['dropout_rate'] = float(tuned_params['dropout_rate'])
    elif model_key == 'auto_model':
        kwargs['units'] = int(tuned_params['units'])
        kwargs['dropout_rate'] = float(tuned_params['dropout_rate'])
        kwargs['num_heads'] = int(tuned_params['num_heads'])

    try:
        model = cls(**kwargs)
    except Exception as e:
        print(f"[ERROR] Failed to instantiate model '{model_key}' with params {kwargs}: {e}")
        sys.exit(1)
    return model.to(device)


def generate_model_description(model_key, model, tuned_params):
    parts = []
    for name, child in model.named_children():
        layer_class = child.__class__.__name__
        details = ""
        if isinstance(child, nn.Embedding):
            details = f"({child.num_embeddings}, {child.embedding_dim})"
        elif isinstance(child, nn.Conv1d):
            details = f"(out_channels={child.out_channels}, kernel_size={child.kernel_size[0]})"
        elif isinstance(child, (nn.LSTM, nn.GRU)):
            details = f"(hidden={child.hidden_size}, layers={child.num_layers}, bidirectional={child.bidirectional})"
        elif isinstance(child, nn.Linear):
            details = f"(in={child.in_features}, out={child.out_features})"
        elif isinstance(child, nn.MultiheadAttention):
            details = f"(num_heads={child.num_heads})"
        elif isinstance(child, nn.Dropout):
            details = f"(p={child.p})"
        
        parts.append(f"{name}: {layer_class}{details}")

    param_str = ", ".join([f"{k}={v}" for k, v in tuned_params.items()])
    desc = " -> ".join(parts) + f" | {param_str}"

    if model_key == 'auto_model':
        desc += (" | AutoModel combines multi-head self-attention with recurrent temporal modeling, "
                 "capturing both global semantic dependencies and local sequential context critical for phishing detection.")
    return desc


def main():
    best_params = load_params()

    # Load data
    X_train_raw = np.load(X_TRAIN_PATH)
    X_test = np.load(X_TEST_PATH)
    y_train_raw = np.ravel(np.load(Y_TRAIN_PATH))
    y_test = np.ravel(np.load(Y_TEST_PATH))
    val_idx = np.load(VAL_IDX_PATH)

    train_idx = np.setdiff1d(np.arange(len(X_train_raw)), val_idx)

    X_tr = X_train_raw[train_idx]
    y_tr = y_train_raw[train_idx]
    X_va = X_train_raw[val_idx]
    y_va = y_train_raw[val_idx]

    # Convert to Tensors
    X_tr_t = torch.tensor(X_tr, dtype=torch.long)
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32).unsqueeze(1)

    X_va_t = torch.tensor(X_va, dtype=torch.long)
    y_va_t = torch.tensor(y_va, dtype=torch.float32).unsqueeze(1)

    X_te_t = torch.tensor(X_test, dtype=torch.long)
    y_te_t = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)

    val_dataset = TensorDataset(X_va_t, y_va_t)
    val_loader = DataLoader(val_dataset, batch_size=512, shuffle=False, num_workers=0)

    test_dataset = TensorDataset(X_te_t, y_te_t)
    test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False, num_workers=0)

    # Generated model descriptions map
    model_descriptions = {}

    # --- WARM-UP & CLEANUP STEP ---
    print("[INFO] Starting Warm-up Phase for GPU kernel initialization...")
    warmup_tr_loader = DataLoader(TensorDataset(X_tr_t[:512], y_tr_t[:512]), batch_size=256, shuffle=False, num_workers=0)
    for model_key in MODEL_KEYS:
        set_seed(42)
        m = instantiate_model(model_key, best_params[model_key])
        lr = float(best_params[model_key]['lr'])
        opt = optim.Adam(m.parameters(), lr=lr)
        criterion = nn.BCELoss()

        # Capture model description from warm-up instance
        if model_key not in model_descriptions:
            model_descriptions[model_key] = generate_model_description(model_key, m, best_params[model_key])

        # 3 training steps
        m.train()
        step = 0
        for bx, by in warmup_tr_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            out = m(bx)
            loss = criterion(out, by)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), max_norm=1.0)
            opt.step()
            step += 1
            if step >= 3:
                break

        # 1 validation step
        m.eval()
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                _ = m(bx)
                break

        del m, opt, criterion
        gc.collect()
        torch.cuda.empty_cache()
    print("[INFO] Warm-up complete.")

    # Data structures for tracking output
    history_json = {m: {} for m in MODEL_KEYS}
    seed_results_data = {m: [] for m in MODEL_KEYS}
    stopping_epochs_dict = {m: {} for m in MODEL_KEYS}
    val_acc_best_epoch_all = {m: [] for m in MODEL_KEYS}  # To determine global best model

    metrics_seed42 = {}

    for model_key in MODEL_KEYS:
        tuned = best_params[model_key]
        lr = float(tuned['lr'])

        for seed in SEEDS:
            seed_str = f"seed_{seed}"
            set_seed(seed)
            g = torch.Generator().manual_seed(seed)

            train_dataset = TensorDataset(X_tr_t, y_tr_t)
            train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True, num_workers=0, generator=g)

            model = instantiate_model(model_key, tuned)
            optimizer = optim.Adam(model.parameters(), lr=lr)
            criterion = nn.BCELoss()

            monitor = ResourceMonitor()
            monitor.start()

            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()

            best_val_loss = float('inf')
            best_val_acc_at_best_loss = 0.0
            best_epoch_num = 1
            patience = 3
            patience_counter = 0
            best_weights = None

            epoch_records = []

            for epoch in range(1, 11):
                t_ep0 = time.perf_counter()
                model.train()
                running_train_loss = 0.0
                train_samples = 0

                for bx, by in train_loader:
                    bx, by = bx.to(device), by.to(device)
                    optimizer.zero_grad()
                    out = model(bx)
                    loss = criterion(out, by)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()

                    running_train_loss += loss.item() * bx.size(0)
                    train_samples += bx.size(0)

                train_loss = running_train_loss / train_samples

                # Validation pass
                model.eval()
                running_val_loss = 0.0
                val_samples = 0
                val_correct = 0

                with torch.no_grad():
                    for bx, by in val_loader:
                        bx, by = bx.to(device), by.to(device)
                        out = model(bx)
                        v_loss = criterion(out, by)
                        running_val_loss += v_loss.item() * bx.size(0)
                        preds = (out >= 0.5).float()
                        val_correct += (preds == by).sum().item()
                        val_samples += bx.size(0)

                val_loss = running_val_loss / val_samples
                val_acc = val_correct / val_samples
                epoch_time_s = round(time.perf_counter() - t_ep0, 4)

                epoch_records.append({
                    "epoch": epoch,
                    "train_loss": round(train_loss, 5),
                    "val_loss": round(val_loss, 5),
                    "val_accuracy": round(val_acc, 5),
                    "epoch_time_s": epoch_time_s
                })

                # Early stopping check on validation loss
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_val_acc_at_best_loss = val_acc
                    best_epoch_num = epoch
                    best_weights = copy.deepcopy(model.state_dict())
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        break

            stopping_epoch_num = len(epoch_records)
            time_s = round(time.perf_counter() - t0, 4)
            resource_metrics = monitor.stop()
            peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)

            # Restore best weights
            if best_weights is not None:
                model.load_state_dict(best_weights)

            # Evaluation on Test Set
            model.eval()
            test_probas = []
            with torch.no_grad():
                for bx, _ in test_loader:
                    bx = bx.to(device)
                    out = model(bx)
                    test_probas.append(out.cpu().numpy())

            proba = np.vstack(test_probas).flatten()
            pred = (proba >= 0.5).astype(np.int8)

            # Metrics evaluation
            acc = float(accuracy_score(y_test, pred))
            prec = float(precision_score(y_test, pred, zero_division=0))
            rec = float(recall_score(y_test, pred, zero_division=0))
            f1 = float(f1_score(y_test, pred, zero_division=0))

            # Save predictions
            pred_file = os.path.join(PRED_DIR, f"{model_key}_seed{seed}.npz")
            np.savez_compressed(pred_file, pred=pred, proba=proba.astype(np.float32))

            # Record history
            history_json[model_key][seed_str] = {
                "best_epoch": best_epoch_num,
                "stopping_epoch": stopping_epoch_num,
                "epochs": epoch_records
            }
            stopping_epochs_dict[model_key][str(seed)] = stopping_epoch_num
            val_acc_best_epoch_all[model_key].append(best_val_acc_at_best_loss)

            seed_entry = {
                "seed": seed,
                "accuracy": round(acc, 5),
                "precision": round(prec, 5),
                "recall": round(rec, 5),
                "f1": round(f1, 5),
                "time_s": time_s,
                "avg_cpu_percent": resource_metrics.get("avg_cpu_percent", 0.0),
                "max_cpu_percent": resource_metrics.get("max_cpu_percent", 0.0),
                "avg_ram_mb": resource_metrics.get("avg_ram_mb", 0.0),
                "max_ram_mb": resource_metrics.get("max_ram_mb", 0.0),
                "avg_ram_private_mb": resource_metrics.get("avg_ram_private_mb", 0.0),
                "max_ram_private_mb": resource_metrics.get("max_ram_private_mb", 0.0),
                "peak_vram_mb": peak_vram_mb
            }
            seed_results_data[model_key].append(seed_entry)

            if seed == 42:
                # Save models for seed 42
                h5_path = os.path.join(MODELS_DIR, f"{model_key}.h5")
                pt_path = os.path.join(MODELS_DIR, f"{model_key}_state.pt")
                torch.save(model, h5_path)
                torch.save(model.state_dict(), pt_path)
                metrics_seed42[model_key] = seed_entry

            # Cleanup
            del model, optimizer, criterion
            gc.collect()
            torch.cuda.empty_cache()

    # Calculate metrics_mean_std over seeds
    metrics_mean_std = {}
    mean_val_acc_dict = {}

    for model_key in MODEL_KEYS:
        entries = seed_results_data[model_key]
        keys_to_aggregate = [
            "accuracy", "precision", "recall", "f1", "time_s",
            "avg_cpu_percent", "max_cpu_percent", "avg_ram_mb", "max_ram_mb",
            "avg_ram_private_mb", "max_ram_private_mb", "peak_vram_mb"
        ]
        metrics_mean_std[model_key] = {}
        for k in keys_to_aggregate:
            vals = [e[k] for e in entries]
            m_val = float(np.mean(vals))
            s_val = float(np.std(vals, ddof=0))
            metrics_mean_std[model_key][k] = [round(m_val, 5), round(s_val, 5)]

        mean_val_acc_dict[model_key] = float(np.mean(val_acc_best_epoch_all[model_key]))

    # Determine best_model by highest mean validation accuracy at best epoch
    best_model_name = max(mean_val_acc_dict, key=mean_val_acc_dict.get)

    # Save history.json
    with open(HISTORY_PATH, 'w') as f:
        json.dump(history_json, f, indent=2)

    # Save seed_results.json
    seed_results_final = {
        "seeds": SEEDS,
        "models": seed_results_data,
        "metrics_mean_std": metrics_mean_std,
        "best_model": best_model_name
    }
    with open(SEED_RESULTS_PATH, 'w') as f:
        json.dump(seed_results_final, f, indent=2)

    # Construct final stdout JSON
    final_output = {
        "ok": True,
        "seeds": SEEDS,
        "architecture_module_md5": auto_models_md5,
        "models_trained": MODEL_KEYS,
        "best_model": best_model_name,
        "model_descriptions": model_descriptions,
        "metrics": metrics_seed42,
        "metrics_mean_std": metrics_mean_std,
        "stopping_epochs": stopping_epochs_dict
    }

    print("<<<JSON_START>>>")
    print(json.dumps(final_output, indent=2))
    print("<<<JSON_END>>>")


if __name__ == '__main__':
    main()
