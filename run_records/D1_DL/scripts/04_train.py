import os
import sys
import json
import time
import math
import hashlib
import shutil
import random
import copy
import gc
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from resource_monitor import ResourceMonitor

# Ensure auto_DL_models exists and import models
ARCH_FILE = 'auto_DL_models.py'
if not os.path.exists(ARCH_FILE):
    raise FileNotFoundError(f"[ERROR] Architecture file '{ARCH_FILE}' not found in current directory.")

try:
    from auto_DL_models import (
        LSTMModel, BiLSTMModel, GRUModel, CNNModel, HybridModel,
        TextCNNModel, StackedLSTMModel, CNNLSTMModel, AutoModel
    )
except ImportError as e:
    raise ImportError(f"[ERROR] Failed to import model architectures from '{ARCH_FILE}': {e}")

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

MODEL_NAMES = ['lstm', 'bilstm', 'gru', 'cnn', 'hybrid', 'text_cnn', 'stacked_lstm', 'cnn_lstm', 'auto_model']
SEEDS = [42, 43, 44, 45, 46]

RUN_DIR = 'C:/TU/deu/tez_v3/thesis_pipeline/DL/runs/run_D1_DL_2026-11-29_20-11-28'
X_TRAIN_PATH = os.path.join(RUN_DIR, 'X_train.npy')
X_TEST_PATH = os.path.join(RUN_DIR, 'X_test.npy')
Y_TRAIN_PATH = os.path.join(RUN_DIR, 'y_train.npy')
Y_TEST_PATH = os.path.join(RUN_DIR, 'y_test.npy')
VAL_IDX_PATH = os.path.join(RUN_DIR, 'val_idx.npy')
PARAMS_PATH = os.path.join(RUN_DIR, 'best_params.json')
MODELS_DIR = os.path.join(RUN_DIR, 'models')
PRED_DIR = os.path.join(RUN_DIR, 'predictions')

def get_file_md5(filepath):
    hasher = hashlib.md5()
    with open(filepath, 'rb') as f:
        hasher.update(f.read())
    return hasher.hexdigest()

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def generate_model_description(model, hyperparams, model_key):
    parts = []
    for name, child in model.named_children():
        layer_class = child.__class__.__name__
        details = ""
        if isinstance(child, nn.Embedding):
            details = f"({child.num_embeddings}, {child.embedding_dim})"
        elif isinstance(child, nn.Conv1d):
            details = f"(in={child.in_channels}, out={child.out_channels}, kernel_size={child.kernel_size[0]})"
        elif isinstance(child, (nn.LSTM, nn.GRU)):
            details = f"(hidden={child.hidden_size}, layers={child.num_layers}, bidirectional={child.bidirectional})"
        elif isinstance(child, nn.Linear):
            details = f"({child.in_features}, {child.out_features})"
        elif isinstance(child, nn.Dropout):
            details = f"(p={child.p})"
        elif isinstance(child, nn.MultiheadAttention):
            details = f"(embed_dim={child.embed_dim}, num_heads={child.num_heads})"
        parts.append(f"{name}: {layer_class}{details}")
    
    desc_str = " -> ".join(parts)
    param_str = ", ".join([f"{k}={v}" for k, v in hyperparams.items()])
    full_desc = f"{desc_str} | {param_str}"
    
    if model_key == 'auto_model':
        full_desc += " AutoModel integrates multi-head self-attention with sequence modelling to capture global context and long-range semantic dependencies crucial for phishing email detection."
        
    return full_desc

def instantiate_model(model_key, params):
    if model_key not in MODEL_CLASS_MAP:
        raise KeyError(f"Unknown model key: {model_key}")
    cls = MODEL_CLASS_MAP[model_key]
    model_kwargs = {k: v for k, v in params.items() if k != 'lr'}
    try:
        model = cls(vocab_size=15000, embed_dim=128, **model_kwargs)
    except Exception as e:
        raise RuntimeError(f"Failed to instantiate model '{model_key}' with params {model_kwargs}: {e}")
    return model

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Using device: {device} - {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(PRED_DIR, exist_ok=True)

    # Compute MD5 and copy auto_DL_models.py to models directory
    arch_md5 = get_file_md5(ARCH_FILE)
    shutil.copy(ARCH_FILE, os.path.join(MODELS_DIR, 'auto_DL_models.py'))

    # Load best hyperparameters
    if not os.path.exists(PARAMS_PATH):
        raise FileNotFoundError(f"[ERROR] Hyperparameters file not found at: {PARAMS_PATH}")
    with open(PARAMS_PATH, 'r') as f:
        best_params = json.load(f)

    for m in MODEL_NAMES:
        if m not in best_params:
            raise KeyError(f"[ERROR] Missing key '{m}' in {PARAMS_PATH}")

    # Load dataset
    X_train_full = np.load(X_TRAIN_PATH)
    y_train_full = np.ravel(np.load(Y_TRAIN_PATH))
    X_test = np.load(X_TEST_PATH)
    y_test = np.ravel(np.load(Y_TEST_PATH))
    val_idx = np.load(VAL_IDX_PATH)

    val_mask = np.zeros(len(X_train_full), dtype=bool)
    val_mask[val_idx] = True

    X_train_split = X_train_full[~val_mask]
    y_train_split = y_train_full[~val_mask]
    X_val_split = X_train_full[val_mask]
    y_val_split = y_train_full[val_mask]

    X_val_t = torch.tensor(X_val_split, dtype=torch.long)
    y_val_t = torch.tensor(y_val_split, dtype=torch.float32).unsqueeze(1)
    val_dataset = TensorDataset(X_val_t, y_val_t)
    val_loader = DataLoader(val_dataset, batch_size=512, shuffle=False, num_workers=0)

    X_test_t = torch.tensor(X_test, dtype=torch.long)
    test_dataset = TensorDataset(X_test_t)
    test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False, num_workers=0)

    # Generate Model Descriptions
    model_descriptions = {}
    for m in MODEL_NAMES:
        dummy_model = instantiate_model(m, best_params[m])
        model_descriptions[m] = generate_model_description(dummy_model, best_params[m], m)
        del dummy_model

    # Warm-up pass for all models
    print("[INFO] Performing GPU warm-up routines...")
    warmup_x = torch.tensor(X_train_split[:256], dtype=torch.long).to(device)
    warmup_y = torch.tensor(y_train_split[:256], dtype=torch.float32).unsqueeze(1).to(device)
    for m in MODEL_NAMES:
        warmup_model = instantiate_model(m, best_params[m]).to(device)
        warmup_opt = optim.Adam(warmup_model.parameters(), lr=best_params[m].get('lr', 0.001))
        warmup_criterion = nn.BCELoss()
        
        warmup_model.train()
        warmup_opt.zero_grad()
        out = warmup_model(warmup_x)
        if out.shape != warmup_y.shape:
            out = out.view_as(warmup_y)
        loss = warmup_criterion(out, warmup_y)
        loss.backward()
        warmup_opt.step()

        del warmup_model, warmup_opt, warmup_criterion
        gc.collect()
        torch.cuda.empty_cache()

    history_dict = {}
    seed_results_dict = {m: [] for m in MODEL_NAMES}
    stopping_epochs_dict = {m: {} for m in MODEL_NAMES}
    val_acc_means = {}

    for model_name in MODEL_NAMES:
        history_dict[model_name] = {}
        params = best_params[model_name]
        lr = params.get('lr', 0.001)

        val_acc_best_epochs = []

        for seed in SEEDS:
            set_seed(seed)
            g = torch.Generator().manual_seed(seed)

            # Data loader for training
            X_tr_t = torch.tensor(X_train_split, dtype=torch.long)
            y_tr_t = torch.tensor(y_train_split, dtype=torch.float32).unsqueeze(1)
            train_dataset = TensorDataset(X_tr_t, y_tr_t)
            train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True, num_workers=0, generator=g)

            model = instantiate_model(model_name, params).to(device)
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
            best_state_dict = copy.deepcopy(model.state_dict())

            epoch_records = []

            for epoch in range(1, 11):
                model.train()
                running_train_loss = 0.0
                total_train_samples = 0

                for bx, by in train_loader:
                    bx, by = bx.to(device), by.to(device)
                    optimizer.zero_grad()
                    out = model(bx)
                    if out.shape != by.shape:
                        out = out.view_as(by)
                    loss = criterion(out, by)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()

                    running_train_loss += loss.item() * len(by)
                    total_train_samples += len(by)

                train_loss = running_train_loss / total_train_samples

                # Validation phase
                model.eval()
                running_val_loss = 0.0
                val_correct = 0
                val_total = 0

                with torch.no_grad():
                    for vx, vy in val_loader:
                        vx, vy = vx.to(device), vy.to(device)
                        vout = model(vx)
                        if vout.shape != vy.shape:
                            vout = vout.view_as(vy)
                        vloss = criterion(vout, vy)
                        running_val_loss += vloss.item() * len(vy)

                        preds = (vout >= 0.5).float()
                        val_correct += (preds == vy).sum().item()
                        val_total += len(vy)

                val_loss = running_val_loss / val_total
                val_acc = val_correct / val_total

                epoch_records.append({
                    "epoch": epoch,
                    "train_loss": round(train_loss, 6),
                    "val_loss": round(val_loss, 6),
                    "val_accuracy": round(val_acc, 6)
                })

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_val_acc_at_best_loss = val_acc
                    best_epoch_num = epoch
                    best_state_dict = copy.deepcopy(model.state_dict())
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        stopping_epoch = epoch
                        break
            else:
                stopping_epoch = 10

            time_s = round(time.perf_counter() - t0, 4)
            peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
            metrics_mon = monitor.stop()

            # Restore best weights
            model.load_state_dict(best_state_dict)

            # Test Evaluation
            model.eval()
            test_probas = []
            with torch.no_grad():
                for (tx,) in test_loader:
                    tx = tx.to(device)
                    tout = model(tx)
                    test_probas.append(tout.cpu().numpy().ravel())

            test_probas = np.concatenate(test_probas, axis=0).astype(np.float32)
            test_preds = (test_probas >= 0.5).astype(np.int8)

            acc = float(accuracy_score(y_test, test_preds))
            prec = float(precision_score(y_test, test_preds, zero_division=0))
            rec = float(recall_score(y_test, test_preds, zero_division=0))
            f1 = float(f1_score(y_test, test_preds, zero_division=0))

            # Save predictions
            pred_file = os.path.join(PRED_DIR, f"{model_name}_seed{seed}.npz")
            np.savez_compressed(pred_file, pred=test_preds, proba=test_probas)

            # Save full model & state dict for seed 42
            if seed == 42:
                model_h5_path = os.path.join(MODELS_DIR, f"{model_name}.h5")
                model_pt_path = os.path.join(MODELS_DIR, f"{model_name}_state.pt")
                torch.save(model, model_h5_path)
                torch.save(model.state_dict(), model_pt_path)

            history_dict[model_name][f"seed_{seed}"] = {
                "best_epoch": best_epoch_num,
                "stopping_epoch": stopping_epoch,
                "epochs": epoch_records
            }

            seed_entry = {
                "seed": seed,
                "accuracy": round(acc, 6),
                "precision": round(prec, 6),
                "recall": round(rec, 6),
                "f1": round(f1, 6),
                "time_s": time_s,
                "avg_cpu_percent": metrics_mon.get("avg_cpu_percent", 0.0),
                "max_cpu_percent": metrics_mon.get("max_cpu_percent", 0.0),
                "avg_ram_mb": metrics_mon.get("avg_ram_mb", 0.0),
                "max_ram_mb": metrics_mon.get("max_ram_mb", 0.0),
                "peak_vram_mb": peak_vram_mb
            }
            seed_results_dict[model_name].append(seed_entry)
            stopping_epochs_dict[model_name][str(seed)] = stopping_epoch
            val_acc_best_epochs.append(best_val_acc_at_best_loss)

            del model, optimizer, criterion, best_state_dict
            gc.collect()
            torch.cuda.empty_cache()

        val_acc_means[model_name] = float(np.mean(val_acc_best_epochs))

    # Calculate mean & std metrics
    metrics_mean_std = {}
    metrics_seed42 = {}
    for model_name in MODEL_NAMES:
        entries = seed_results_dict[model_name]
        accs = [e["accuracy"] for e in entries]
        precs = [e["precision"] for e in entries]
        recs = [e["recall"] for e in entries]
        f1s = [e["f1"] for e in entries]
        times = [e["time_s"] for e in entries]

        metrics_mean_std[model_name] = {
            "accuracy": [round(float(np.mean(accs)), 6), round(float(np.std(accs, ddof=0)), 6)],
            "precision": [round(float(np.mean(precs)), 6), round(float(np.std(precs, ddof=0)), 6)],
            "recall": [round(float(np.mean(recs)), 6), round(float(np.std(recs, ddof=0)), 6)],
            "f1": [round(float(np.mean(f1s)), 6), round(float(np.std(f1s, ddof=0)), 6)],
            "time_s": [round(float(np.mean(times)), 6), round(float(np.std(times, ddof=0)), 6)]
        }

        # Seed 42 entry
        seed42_entry = next(e for e in entries if e["seed"] == 42)
        metrics_seed42[model_name] = seed42_entry

    best_model_name = max(val_acc_means, key=val_acc_means.get)

    # Save history.json
    history_path = os.path.join(RUN_DIR, 'history.json')
    with open(history_path, 'w') as f:
        json.dump(history_dict, f, indent=2)

    # Save seed_results.json
    seed_results_full = {
        "seeds": SEEDS,
        "models": seed_results_dict,
        "metrics_mean_std": metrics_mean_std,
        "best_model": best_model_name
    }
    seed_results_path = os.path.join(RUN_DIR, 'seed_results.json')
    with open(seed_results_path, 'w') as f:
        json.dump(seed_results_full, f, indent=2)

    output_json = {
        "ok": True,
        "seeds": SEEDS,
        "architecture_module_md5": arch_md5,
        "models_trained": MODEL_NAMES,
        "best_model": best_model_name,
        "model_descriptions": model_descriptions,
        "metrics": metrics_seed42,
        "metrics_mean_std": metrics_mean_std,
        "stopping_epochs": stopping_epochs_dict
    }

    print("<<<JSON_START>>>")
    print(json.dumps(output_json, indent=2))
    print("<<<JSON_END>>>")

if __name__ == '__main__':
    main()
