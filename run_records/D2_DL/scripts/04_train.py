import os
import sys
import shutil
import json
import time
import hashlib
import random
import copy
import gc
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from resource_monitor import ResourceMonitor

# Mandatory CUDA acceleration setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[INFO] Using device: {device} - {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

# Architecture module verification and imports
AUTO_MODELS_PATH = 'auto_DL_models.py'
if not os.path.exists(AUTO_MODELS_PATH):
    print(f"[ERROR] Architecture file '{AUTO_MODELS_PATH}' not found!")
    sys.exit(1)

try:
    from auto_DL_models import (
        LSTMModel, BiLSTMModel, GRUModel, CNNModel, HybridModel,
        TextCNNModel, StackedLSTMModel, CNNLSTMModel, AutoModel
    )
except ImportError as e:
    print(f"[ERROR] Failed to import architectures from {AUTO_MODELS_PATH}: {e}")
    sys.exit(1)

MODEL_CLASSES = {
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

def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def create_model_instance(model_name, best_params_dict):
    if model_name not in MODEL_CLASSES:
        raise ValueError(f"Unknown model name: {model_name}")
    cls = MODEL_CLASSES[model_name]
    if model_name not in best_params_dict:
        raise KeyError(f"Missing parameters for model '{model_name}' in best_params.json")
    
    params = copy.deepcopy(best_params_dict[model_name])
    params.pop('lr', None)
    
    try:
        model = cls(**params)
    except TypeError as err:
        print(f"[ERROR] Constructor mismatch for model '{model_name}' with params {params}: {err}")
        sys.exit(1)
    return model

def generate_model_description(model, params_dict, model_name):
    layer_strs = []
    for name, child in model.named_children():
        c_type = child.__class__.__name__
        if isinstance(child, nn.Embedding):
            layer_strs.append(f"{name}: Embedding({child.num_embeddings}, {child.embedding_dim})")
        elif isinstance(child, nn.Conv1d):
            layer_strs.append(f"{name}: Conv1d(in={child.in_channels}, out={child.out_channels}, k={child.kernel_size[0]})")
        elif isinstance(child, (nn.LSTM, nn.GRU)):
            layer_strs.append(f"{name}: {c_type}(hidden={child.hidden_size}, layers={child.num_layers}, bidirectional={child.bidirectional})")
        elif isinstance(child, nn.Linear):
            layer_strs.append(f"{name}: Linear(in={child.in_features}, out={child.out_features})")
        elif isinstance(child, nn.Dropout):
            layer_strs.append(f"{name}: Dropout(p={child.p})")
        elif isinstance(child, nn.MultiheadAttention):
            layer_strs.append(f"{name}: MultiheadAttention(embed_dim={child.embed_dim}, num_heads={child.num_heads})")
        elif isinstance(child, nn.ModuleList):
            layer_strs.append(f"{name}: ModuleList(len={len(child)})")
        else:
            layer_strs.append(f"{name}: {c_type}")
    
    hyper_str = ", ".join([f"{k}={v}" for k, v in params_dict.items()])
    desc = " -> ".join(layer_strs) + f" | {hyper_str}"
    
    if model_name == 'auto_model':
        desc += " -- AutoModel incorporates multi-head self-attention and dense representations to capture long-range contextual dependencies and key lexical patterns, well-suited for identifying subtle phishing and social engineering anomalies in text."
        
    return desc

def main():
    base_run_dir = 'C:/TU/deu/tez_v3/thesis_pipeline/DL/runs/run_D2_DL_2026-11-30_13-19-15'
    models_dir = os.path.join(base_run_dir, 'models')
    predictions_dir = os.path.join(base_run_dir, 'predictions')
    
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(predictions_dir, exist_ok=True)
    
    # Compute MD5 and copy auto_DL_models.py
    with open(AUTO_MODELS_PATH, 'rb') as f:
        arch_md5 = hashlib.md5(f.read()).hexdigest()
    shutil.copy(AUTO_MODELS_PATH, os.path.join(models_dir, 'auto_DL_models.py'))
    
    # Paths
    x_train_path = os.path.join(base_run_dir, 'X_train.npy')
    x_test_path = os.path.join(base_run_dir, 'X_test.npy')
    y_train_path = os.path.join(base_run_dir, 'y_train.npy')
    y_test_path = os.path.join(base_run_dir, 'y_test.npy')
    val_idx_path = os.path.join(base_run_dir, 'val_idx.npy')
    params_path = os.path.join(base_run_dir, 'best_params.json')
    
    if not os.path.exists(params_path):
        print(f"[ERROR] Hyperparameters file not found at: {params_path}")
        sys.exit(1)
        
    with open(params_path, 'r') as f:
        best_params = json.load(f)
        
    # Load Data
    X_train_full = np.load(x_train_path)
    X_test = np.load(x_test_path)
    y_train_full = np.ravel(np.load(y_train_path))
    y_test = np.ravel(np.load(y_test_path))
    val_idx = np.load(val_idx_path)
    
    val_mask = np.zeros(len(X_train_full), dtype=bool)
    val_mask[val_idx] = True
    
    X_train, y_train = X_train_full[~val_mask], y_train_full[~val_mask]
    X_val, y_val = X_train_full[val_mask], y_train_full[val_mask]
    
    # Tensors
    X_tr_t = torch.tensor(X_train, dtype=torch.long)
    y_tr_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    X_va_t = torch.tensor(X_val, dtype=torch.long)
    y_va_t = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)
    X_te_t = torch.tensor(X_test, dtype=torch.long)
    y_te_t = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)
    
    val_loader = DataLoader(TensorDataset(X_va_t, y_va_t), batch_size=512, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(TensorDataset(X_te_t, y_te_t), batch_size=512, shuffle=False, num_workers=0, pin_memory=True)
    
    SEEDS = [42, 43, 44, 45, 46]
    MODEL_NAMES = ["lstm", "bilstm", "gru", "cnn", "hybrid", "text_cnn", "stacked_lstm", "cnn_lstm", "auto_model"]
    
    # Generate model descriptions
    model_descriptions = {}
    for m_name in MODEL_NAMES:
        dummy_m = create_model_instance(m_name, best_params)
        model_descriptions[m_name] = generate_model_description(dummy_m, best_params[m_name], m_name)
        del dummy_m
    gc.collect()
    
    # Warm-up pass before measured runs
    print("[INFO] Running warm-up pass for all 9 architectures...")
    dummy_x_tr = X_tr_t[:256].to(device)
    dummy_y_tr = y_tr_t[:256].to(device)
    dummy_x_va = X_va_t[:512].to(device)
    dummy_criterion = nn.BCELoss()
    
    for m_name in MODEL_NAMES:
        m_temp = create_model_instance(m_name, best_params).to(device)
        m_opt = optim.Adam(m_temp.parameters(), lr=best_params[m_name].get('lr', 0.001))
        
        # 3 training steps
        for _ in range(3):
            m_opt.zero_grad()
            out = m_temp(dummy_x_tr)
            l = dummy_criterion(out, dummy_y_tr)
            l.backward()
            m_opt.step()
            
        # 1 evaluation pass
        m_temp.eval()
        with torch.no_grad():
            _ = m_temp(dummy_x_va)
            
        del m_temp, m_opt
        gc.collect()
        torch.cuda.empty_cache()
    print("[INFO] Warm-up complete.")
    
    history_json = {}
    seed_results_json = {
        "seeds": SEEDS,
        "models": {},
        "metrics_mean_std": {},
        "best_model": ""
    }
    stopping_epochs_json = {}
    
    val_acc_means = {}
    
    for m_name in MODEL_NAMES:
        history_json[m_name] = {}
        seed_results_json["models"][m_name] = []
        stopping_epochs_json[m_name] = {}
        val_accs_best_epoch_list = []
        
        lr = best_params[m_name].get('lr', 0.001)
        
        for s in SEEDS:
            set_seed(s)
            g = torch.Generator().manual_seed(s)
            train_loader = DataLoader(
                TensorDataset(X_tr_t, y_tr_t),
                batch_size=256,
                shuffle=True,
                num_workers=0,
                generator=g,
                pin_memory=True
            )
            
            model = create_model_instance(m_name, best_params).to(device)
            optimizer = optim.Adam(model.parameters(), lr=lr)
            criterion = nn.BCELoss()
            
            torch.cuda.reset_peak_memory_stats()
            monitor = ResourceMonitor()
            monitor.start()
            
            t0 = time.perf_counter()
            
            best_val_loss = float('inf')
            best_val_acc_at_best_epoch = 0.0
            patience = 3
            patience_counter = 0
            best_epoch = 1
            best_state_dict = None
            epochs_history = []
            
            for epoch in range(1, 11):
                t_ep_start = time.perf_counter()
                model.train()
                running_train_loss = 0.0
                total_train_samples = 0
                
                for batch_x, batch_y in train_loader:
                    batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                    optimizer.zero_grad()
                    outputs = model(batch_x)
                    loss = criterion(outputs, batch_y)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    
                    running_train_loss += loss.item() * len(batch_y)
                    total_train_samples += len(batch_y)
                    
                train_loss = running_train_loss / total_train_samples
                
                # Validation loop
                model.eval()
                running_val_loss = 0.0
                val_correct = 0
                total_val_samples = 0
                
                with torch.no_grad():
                    for batch_x, batch_y in val_loader:
                        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                        outputs = model(batch_x)
                        loss = criterion(outputs, batch_y)
                        running_val_loss += loss.item() * len(batch_y)
                        preds_b = (outputs >= 0.5).float()
                        val_correct += (preds_b == batch_y).sum().item()
                        total_val_samples += len(batch_y)
                        
                val_loss = running_val_loss / total_val_samples
                val_acc = val_correct / total_val_samples
                ep_time = round(time.perf_counter() - t_ep_start, 4)
                
                epochs_history.append({
                    "epoch": epoch,
                    "train_loss": round(train_loss, 6),
                    "val_loss": round(val_loss, 6),
                    "val_accuracy": round(val_acc, 6),
                    "epoch_time_s": ep_time
                })
                
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_val_acc_at_best_epoch = val_acc
                    best_epoch = epoch
                    patience_counter = 0
                    best_state_dict = copy.deepcopy(model.state_dict())
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        break
                        
            time_s = round(time.perf_counter() - t0, 4)
            res_metrics = monitor.stop()
            peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 4)
            stopping_epoch = len(epochs_history)
            
            # Restore best weights
            if best_state_dict is not None:
                model.load_state_dict(best_state_dict)
                
            # Test Evaluation
            model.eval()
            all_probas = []
            with torch.no_grad():
                for batch_x, _ in test_loader:
                    batch_x = batch_x.to(device)
                    outputs = model(batch_x)
                    all_probas.append(outputs.cpu().numpy())
                    
            proba = np.vstack(all_probas).ravel().astype(np.float32)
            pred = (proba >= 0.5).astype(np.int8)
            
            test_acc = accuracy_score(y_test, pred)
            test_prec = precision_score(y_test, pred, zero_division=0)
            test_rec = recall_score(y_test, pred, zero_division=0)
            test_f1 = f1_score(y_test, pred, zero_division=0)
            
            # Save predictions
            pred_file = os.path.join(predictions_dir, f"{m_name}_seed{s}.npz")
            np.savez_compressed(pred_file, pred=pred, proba=proba)
            
            # Save model for seed 42 only
            if s == 42:
                model_h5_path = os.path.join(models_dir, f"{m_name}.h5")
                model_pt_path = os.path.join(models_dir, f"{m_name}_state.pt")
                torch.save(model, model_h5_path)
                torch.save(model.state_dict(), model_pt_path)
                
            # History recording
            history_json[m_name][f"seed_{s}"] = {
                "best_epoch": best_epoch,
                "stopping_epoch": stopping_epoch,
                "epochs": epochs_history
            }
            
            stopping_epochs_json[m_name][str(s)] = stopping_epoch
            val_accs_best_epoch_list.append(best_val_acc_at_best_epoch)
            
            seed_entry = {
                "seed": s,
                "accuracy": round(float(test_acc), 6),
                "precision": round(float(test_prec), 6),
                "recall": round(float(test_rec), 6),
                "f1": round(float(test_f1), 6),
                "time_s": time_s,
                "avg_cpu_percent": res_metrics["avg_cpu_percent"],
                "max_cpu_percent": res_metrics["max_cpu_percent"],
                "avg_ram_mb": res_metrics["avg_ram_mb"],
                "max_ram_mb": res_metrics["max_ram_mb"],
                "avg_ram_private_mb": res_metrics["avg_ram_private_mb"],
                "max_ram_private_mb": res_metrics["max_ram_private_mb"],
                "peak_vram_mb": peak_vram_mb
            }
            seed_results_json["models"][m_name].append(seed_entry)
            
            del model, optimizer
            gc.collect()
            torch.cuda.empty_cache()
            
        val_acc_means[m_name] = float(np.mean(val_accs_best_epoch_list))
        
        # Calculate mean and std for seed_results_json
        m_entries = seed_results_json["models"][m_name]
        metrics_keys = ["accuracy", "precision", "recall", "f1", "time_s",
                        "avg_cpu_percent", "max_cpu_percent", "avg_ram_mb",
                        "max_ram_mb", "avg_ram_private_mb", "max_ram_private_mb", "peak_vram_mb"]
        
        m_mean_std = {}
        for mk in metrics_keys:
            vals = [entry[mk] for entry in m_entries]
            m_mean_std[mk] = [round(float(np.mean(vals)), 6), round(float(np.std(vals, ddof=0)), 6)]
            
        seed_results_json["metrics_mean_std"][m_name] = m_mean_std

    best_model_name = max(val_acc_means, key=val_acc_means.get)
    seed_results_json["best_model"] = best_model_name
    
    # Save history.json and seed_results.json
    with open(os.path.join(base_run_dir, 'history.json'), 'w') as f:
        json.dump(history_json, f, indent=2)
        
    with open(os.path.join(base_run_dir, 'seed_results.json'), 'w') as f:
        json.dump(seed_results_json, f, indent=2)
        
    # Build output metrics dict for seed-42
    seed_42_metrics = {}
    for m_name in MODEL_NAMES:
        for entry in seed_results_json["models"][m_name]:
            if entry["seed"] == 42:
                seed_42_metrics[m_name] = entry
                break

    output_json = {
        "ok": True,
        "seeds": SEEDS,
        "architecture_module_md5": arch_md5,
        "models_trained": MODEL_NAMES,
        "best_model": best_model_name,
        "model_descriptions": model_descriptions,
        "metrics": seed_42_metrics,
        "metrics_mean_std": seed_results_json["metrics_mean_std"],
        "stopping_epochs": stopping_epochs_json
    }

    print("<<<JSON_START>>>")
    print(json.dumps(output_json, indent=2))
    print("<<<JSON_END>>>")

if __name__ == '__main__':
    main()
