import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    auc,
    roc_auc_score,
    confusion_matrix,
)

def main():
    # Pipeline configuration & paths
    run_dir = "C:/TU/deu/tez_v3/thesis_pipeline/DL/runs/run_D1_DL_2026-11-29_20-11-28"
    y_test_path = os.path.join(run_dir, "y_test.npy")
    predictions_dir = os.path.join(run_dir, "predictions")
    
    results_json_path = os.path.join(run_dir, "auto_ML_results.json")
    roc_json_path = os.path.join(run_dir, "roc_curve_data.json")
    
    roc_plot_path = os.path.join(run_dir, "roc_curve.png")
    cm_plot_path = os.path.join(run_dir, "confusion_matrix.png")
    performance_plot_path = os.path.join(run_dir, "model_performance_comparison.png")
    time_plot_path = os.path.join(run_dir, "model_training_time_comparison.png")
    resource_plot_path = os.path.join(run_dir, "model_resource_comparison.png")

    raw_models = ["lstm", "bilstm", "gru", "cnn", "hybrid", "text_cnn", "stacked_lstm", "cnn_lstm", "auto_model"]
    
    training_metrics = {
        "lstm": {"seed":42,"accuracy":0.96232,"precision":0.94745,"recall":0.9518,"f1":0.94962,"time_s":14.3751,"avg_cpu_percent":115.81,"max_cpu_percent":169.8,"avg_ram_mb":1781.73,"max_ram_mb":1793.25,"avg_ram_private_mb":8643.79,"max_ram_private_mb":8934.11,"peak_vram_mb":2571.04,"description":"embedding: Embedding(15000, 128) -> lstm: LSTM(hidden=128, layers=1, bidirectional=False) -> dropout: Dropout(p=0.1185801650879991) -> fc: Linear(in=128, out=1) -> sigmoid: Sigmoid | lr=0.0037183641805732083, units=128, dropout_rate=0.1185801650879991"},
        "bilstm": {"seed":42,"accuracy":0.96203,"precision":0.93225,"recall":0.96863,"f1":0.95009,"time_s":21.5847,"avg_cpu_percent":111.59,"max_cpu_percent":176.4,"avg_ram_mb":1787.77,"max_ram_mb":1787.93,"avg_ram_private_mb":10576.11,"max_ram_private_mb":11005.58,"peak_vram_mb":3587.55,"description":"embedding: Embedding(15000, 128) -> lstm: LSTM(hidden=128, layers=1, bidirectional=True) -> dropout: Dropout(p=0.3115036332279534) -> fc: Linear(in=256, out=1) -> sigmoid: Sigmoid | lr=0.006178432004308182, units=128, dropout_rate=0.3115036332279534"},
        "gru": {"seed":42,"accuracy":0.97802,"precision":0.96804,"recall":0.97322,"f1":0.97062,"time_s":6.3723,"avg_cpu_percent":112.07,"max_cpu_percent":169.8,"avg_ram_mb":1787.8,"max_ram_mb":1787.96,"avg_ram_private_mb":7960.3,"max_ram_private_mb":8261.45,"peak_vram_mb":2069.4,"description":"embedding: Embedding(15000, 128) -> gru: GRU(hidden=128, layers=1, bidirectional=False) -> dropout: Dropout(p=0.37886235933603785) -> fc: Linear(in=128, out=1) -> sigmoid: Sigmoid | lr=0.009805035004450208, units=128, dropout_rate=0.37886235933603785"},
        "cnn": {"seed":42,"accuracy":0.97716,"precision":0.98345,"recall":0.95486,"f1":0.96894,"time_s":4.0025,"avg_cpu_percent":99.99,"max_cpu_percent":166.2,"avg_ram_mb":1787.94,"max_ram_mb":1788.12,"avg_ram_private_mb":4646.07,"max_ram_private_mb":4691.68,"peak_vram_mb":458.89,"description":"embedding: Embedding(15000, 128) -> conv: Conv1d(out_channels=128, kernel_size=5) -> relu: ReLU -> pool: AdaptiveMaxPool1d -> dropout: Dropout(p=0.2) -> fc: Linear(in=128, out=1) -> sigmoid: Sigmoid | lr=0.008681223927448451, filters=128, kernel_size=5"},
        "hybrid": {"seed":42,"accuracy":0.97459,"precision":0.96277,"recall":0.9694,"f1":0.96607,"time_s":3.9332,"avg_cpu_percent":106.33,"max_cpu_percent":166.2,"avg_ram_mb":1787.03,"max_ram_mb":1787.17,"avg_ram_private_mb":4634.6,"max_ram_private_mb":4670.62,"peak_vram_mb":458.97,"description":"embedding: Embedding(15000, 128) -> conv: Conv1d(out_channels=128, kernel_size=5) -> relu: ReLU -> pool: AdaptiveMaxPool1d -> fc1: Linear(in=128, out=32) -> dropout: Dropout(p=0.36850754592708684) -> fc2: Linear(in=32, out=1) -> sigmoid: Sigmoid | lr=0.0064465231834631076, filters=128, units=32, dropout_rate=0.36850754592708684"},
        "text_cnn": {"seed":42,"accuracy":0.96945,"precision":0.94978,"recall":0.9694,"f1":0.95949,"time_s":4.9677,"avg_cpu_percent":105.39,"max_cpu_percent":169.8,"avg_ram_mb":1787.34,"max_ram_mb":1794.13,"avg_ram_private_mb":4698.63,"max_ram_private_mb":4786.46,"peak_vram_mb":409.08,"description":"embedding: Embedding(15000, 128) -> conv1: Conv1d(out_channels=32, kernel_size=3) -> conv2: Conv1d(out_channels=32, kernel_size=4) -> conv3: Conv1d(out_channels=32, kernel_size=5) -> relu: ReLU -> pool: AdaptiveMaxPool1d -> dropout: Dropout(p=0.11361780238356653) -> fc: Linear(in=96, out=1) -> sigmoid: Sigmoid | lr=0.007920904127212712, filters=32, dropout_rate=0.11361780238356653"},
        "stacked_lstm": {"seed":42,"accuracy":0.94862,"precision":0.92657,"recall":0.9365,"f1":0.93151,"time_s":21.6632,"avg_cpu_percent":109.82,"max_cpu_percent":169.8,"avg_ram_mb":1795.76,"max_ram_mb":1796.19,"avg_ram_private_mb":9017.36,"max_ram_private_mb":9349.28,"peak_vram_mb":2587.55,"description":"embedding: Embedding(15000, 128) -> lstm: LSTM(hidden=128, layers=2, bidirectional=False) -> dropout: Dropout(p=0.17394178221021084) -> fc: Linear(in=128, out=1) -> sigmoid: Sigmoid | lr=0.0021137059440645744, units=128, dropout_rate=0.17394178221021084"},"cnn_lstm": {"seed":42,"accuracy":0.97602,"precision":0.96858,"recall":0.9671,"f1":0.96784,"time_s":4.7771,"avg_cpu_percent":108.87,"max_cpu_percent":169.8,"avg_ram_mb":1790.1,"max_ram_mb":1796.41,"avg_ram_private_mb":5294.16,"max_ram_private_mb":5398.82,"peak_vram_mb":694.59,"description":"embedding: Embedding(15000, 128) -> conv: Conv1d(out_channels=64, kernel_size=5) -> relu: ReLU -> pool: MaxPool1d -> lstm: LSTM(hidden=64, layers=1, bidirectional=False) -> dropout: Dropout(p=0.2) -> fc: Linear(in=64, out=1) -> sigmoid: Sigmoid | lr=0.00869614241329, filters=64, units=64"},"auto_model": {"seed":42,"accuracy":0.97659,"precision":0.97964,"recall":0.95715,"f1":0.96827,"time_s":17.8857,"avg_cpu_percent":113.41,"max_cpu_percent":169.8,"avg_ram_mb":1797.41,"max_ram_mb":1797.48,"avg_ram_private_mb":8878.92,"max_ram_private_mb":9145.06,"peak_vram_mb":3204.66,"description":"embedding: Embedding(15000, 128) -> gru: GRU(hidden=64, layers=1, bidirectional=True) -> attn: MultiheadAttention(num_heads=4) -> pool: AdaptiveMaxPool1d -> fc1: Linear(in=128, out=64) -> relu: ReLU -> dropout: Dropout(p=0.10718475024592805) -> fc2: Linear(in=64, out=1) -> sigmoid: Sigmoid | lr=0.00869614241329, units=64, num_heads=4, dropout_rate=0.10718475024592805 | AutoModel combines multi-head self-attention with recurrent temporal modeling, capturing both global semantic dependencies and local sequential context critical for phishing detection."}
    }

    # Dynamic name mapping for Academic and standard formatting
    formatted_name_map = {
        "lstm": "LSTM",
        "bilstm": "BiLSTM",
        "gru": "GRU",
        "cnn": "CNN",
        "hybrid": "Hybrid (CNN + FC)",
        "text_cnn": "TextCNN (Multi-Kernel CNN)",
        "stacked_lstm": "Stacked LSTM",
        "cnn_lstm": "CNN-LSTM (CNN + LSTM)",
        "auto_model": "auto_model (BiGRU + Attention)"
    }

    # Load test ground truth
    if not os.path.exists(y_test_path):
        raise FileNotFoundError(f"Test labels path not found: {y_test_path}")
    y_test = np.ravel(np.load(y_test_path)).astype(int)

    # Check for seed_results.json
    seed_results_path = os.path.join(run_dir, "seed_results.json")
    seed_data = None
    if os.path.exists(seed_results_path):
        with open(seed_results_path, "r", encoding="utf-8") as f:
            seed_data = json.load(f).get("metrics_mean_std", {})

    # Evaluate predictions and collect metrics
    results_summary = {}
    roc_data = {}
    evaluation_store = {}

    for raw_name in raw_models:
        pred_file = os.path.join(predictions_dir, f"{raw_name}_seed42.npz")
        if not os.path.exists(pred_file):
            raise FileNotFoundError(f"Missing prediction file for model '{raw_name}': {pred_file}")

        data = np.load(pred_file)
        pred = np.ravel(data["pred"]).astype(int)
        proba = np.ravel(data["proba"])

        if len(pred) != len(y_test):
            raise ValueError(f"Mismatch in length between y_test ({len(y_test)}) and pred ({len(pred)}) for model '{raw_name}'.")

        acc = float(accuracy_score(y_test, pred))
        prec = float(precision_score(y_test, pred, zero_division=0))
        rec = float(recall_score(y_test, pred, zero_division=0))
        f1 = float(f1_score(y_test, pred, zero_division=0))

        fpr, tpr, _ = roc_curve(y_test, proba)
        auc_val = float(auc(fpr, tpr))

        fmt_name = formatted_name_map.get(raw_name, raw_name)
        meta = training_metrics.get(raw_name, {})

        model_summary = {
            "model_name": fmt_name,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "auc": auc_val,
            "time_s": meta.get("time_s", 0.0),
            "avg_cpu_percent": meta.get("avg_cpu_percent", 0.0),
            "max_cpu_percent": meta.get("max_cpu_percent", 0.0),
            "avg_ram_mb": meta.get("avg_ram_mb", 0.0),
            "max_ram_mb": meta.get("max_ram_mb", 0.0),
            "description": meta.get("description", "")
        }

        if seed_data is not None:
            if raw_name not in seed_data:
                raise KeyError(f"Model '{raw_name}' not found in seed_results.json metrics_mean_std.")
            m_std = seed_data[raw_name]
            model_summary["accuracy_mean"] = float(m_std["accuracy"][0])
            model_summary["accuracy_std"] = float(m_std["accuracy"][1])
            model_summary["f1_mean"] = float(m_std["f1"][0])
            model_summary["f1_std"] = float(m_std["f1"][1])
            model_summary["precision_mean"] = float(m_std["precision"][0])
            model_summary["precision_std"] = float(m_std["precision"][1])
            model_summary["recall_mean"] = float(m_std["recall"][0])
            model_summary["recall_std"] = float(m_std["recall"][1])

        results_summary[fmt_name] = model_summary
        roc_data[fmt_name] = {
            "fpr": [float(x) for x in fpr],
            "tpr": [float(x) for x in tpr],
            "auc": auc_val
        }

        cm = confusion_matrix(y_test, pred)
        evaluation_store[raw_name] = {
            "fmt_name": fmt_name,
            "acc": acc,
            "prec": prec,
            "rec": rec,
            "f1": f1,
            "auc": auc_val,
            "cm": cm,
            "time_s": meta.get("time_s", 0.0),
            "avg_cpu": meta.get("avg_cpu_percent", 0.0),
            "max_cpu": meta.get("max_cpu_percent", 0.0),
            "avg_ram": meta.get("avg_ram_mb", 0.0),
            "max_ram": meta.get("max_ram_mb", 0.0)
        }

    # Save JSON Outputs
    with open(results_json_path, "w", encoding="utf-8") as f:
        json.dump(results_summary, f, indent=2)

    with open(roc_json_path, "w", encoding="utf-8") as f:
        json.dump(roc_data, f, indent=2)

    # Set overall aesthetic style for plots
    sns.set_theme(style="whitegrid", palette="muted")
    plt.rcParams.update({'font.sans-serif': 'Arial', 'font.family': 'sans-serif'})

    # 1. Plot ROC Curves
    plt.figure(figsize=(9, 7))
    for fmt_name, r_info in roc_data.items():
        plt.plot(r_info["fpr"], r_info["tpr"], lw=2, label=f"{fmt_name} (AUC = {r_info['auc']:.4f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=1.5, linestyle="--", label="Random Chance")
    plt.xlim([-0.01, 1.01])
    plt.ylim([-0.01, 1.01])
    plt.xlabel("False Positive Rate", fontsize=12, fontweight='bold')
    plt.ylabel("True Positive Rate", fontsize=12, fontweight='bold')
    plt.title("Receiver Operating Characteristic (ROC) Curves", fontsize=14, fontweight='bold', pad=12)
    plt.legend(loc="lower right", fontsize=9, frameon=True)
    plt.tight_layout()
    plt.savefig(roc_plot_path, dpi=300)
    plt.close()

    # 2. Confusion Matrices
    # A. Combined Subplots Figure
    n_models = len(raw_models)
    cols = 3
    rows = (n_models + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
    axes = axes.flatten()

    for idx, raw_name in enumerate(raw_models):
        ax = axes[idx]
        ax.grid(False)
        info = evaluation_store[raw_name]
        cm = info["cm"]
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        annot_labels = np.array([
            [f"{cm[i, j]}\n({cm_normalized[i, j]:.1%})" for j in range(2)]
            for i in range(2)
        ])
        
        sns.heatmap(
            cm_normalized,
            annot=annot_labels,
            fmt="",
            cmap="Blues",
            vmin=0.0,
            vmax=1.0,
            cbar=True,
            ax=ax,
            xticklabels=["Safe", "Phishing"],
            yticklabels=["Safe", "Phishing"],
            annot_kws={"size": 11, "weight": "bold"}
        )
        ax.set_title(f"{info['fmt_name']}", fontsize=12, fontweight='bold', pad=8)
        ax.set_xlabel("Predicted Label", fontsize=10)
        ax.set_ylabel("True Label", fontsize=10)

    # Hide unused subplots if any
    for idx in range(n_models, len(axes)):
        fig.delaxes(axes[idx])

    plt.suptitle("Confusion Matrix Comparison Across Models", fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(cm_plot_path, dpi=300)
    plt.close()

    # B. Individual Confusion Matrices
    for raw_name in raw_models:
        clean_model_name = raw_name
        indiv_cm_path = os.path.join(run_dir, f"confusion_matrix_{clean_model_name}.png")
        
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.grid(False)
        info = evaluation_store[raw_name]
        cm = info["cm"]
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        annot_labels = np.array([
            [f"{cm[i, j]}\n({cm_normalized[i, j]:.1%})" for j in range(2)]
            for i in range(2)
        ])
        
        sns.heatmap(
            cm_normalized,
            annot=annot_labels,
            fmt="",
            cmap="Blues",
            vmin=0.0,
            vmax=1.0,
            cbar=True,
            ax=ax,
            xticklabels=["Safe", "Phishing"],
            yticklabels=["Safe", "Phishing"],
            annot_kws={"size": 13, "weight": "bold"}
        )
        ax.set_title(f"Confusion Matrix - {info['fmt_name']}", fontsize=13, fontweight='bold', pad=10)
        ax.set_xlabel("Predicted Label", fontsize=11, fontweight='bold')
        ax.set_ylabel("True Label", fontsize=11, fontweight='bold')
        plt.tight_layout()
        plt.savefig(indiv_cm_path, dpi=300)
        plt.close()

    # 3. Model Performance Comparison Plot
    fmt_names = [evaluation_store[m]["fmt_name"] for m in raw_models]
    accs = [evaluation_store[m]["acc"] for m in raw_models]
    precs = [evaluation_store[m]["prec"] for m in raw_models]
    recs = [evaluation_store[m]["rec"] for m in raw_models]
    f1s = [evaluation_store[m]["f1"] for m in raw_models]

    x = np.arange(len(fmt_names))
    width = 0.2

    fig, ax = plt.subplots(figsize=(14, 7))
    rects1 = ax.bar(x - 1.5 * width, accs, width, label='Accuracy', color='#2b5c8f')
    rects2 = ax.bar(x - 0.5 * width, precs, width, label='Precision', color='#4682b4')
    rects3 = ax.bar(x + 0.5 * width, recs, width, label='Recall', color='#6baed6')
    rects4 = ax.bar(x + 1.5 * width, f1s, width, label='F1-Score', color='#9ecae1')

    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Model Performance Metrics Comparison', fontsize=15, fontweight='bold', pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(fmt_names, rotation=20, ha="right", fontsize=10, fontweight='bold')
    ax.set_ylim([0.85, 1.02])
    ax.legend(loc='lower right', fontsize=11, frameon=True)

    # Add numeric labels on top of bars
    for rects in [rects1, rects2, rects3, rects4]:
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.3f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=7, rotation=90)

    plt.tight_layout()
    plt.savefig(performance_plot_path, dpi=300)
    plt.close()

    # 4. Training Time Comparison Plot
    times = [evaluation_store[m]["time_s"] for m in raw_models]
    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.bar(fmt_names, times, color='#3182bd', width=0.55)
    ax.set_ylabel('Training Time (seconds)', fontsize=12, fontweight='bold')
    ax.set_title('Model Training Time Comparison', fontsize=14, fontweight='bold', pad=12)
    ax.set_xticklabels(fmt_names, rotation=20, ha="right", fontsize=10, fontweight='bold')
    
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, yval + 0.3, f"{yval:.2f}s", ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax.set_ylim([0, max(times) * 1.15])
    plt.tight_layout()
    plt.savefig(time_plot_path, dpi=300)
    plt.close()

    # 5. Hardware Resource Consumption Plot (Dual-Subplot)
    avg_cpu = [evaluation_store[m]["avg_cpu"] for m in raw_models]
    max_cpu = [evaluation_store[m]["max_cpu"] for m in raw_models]
    avg_ram = [evaluation_store[m]["avg_ram"] for m in raw_models]
    max_ram = [evaluation_store[m]["max_ram"] for m in raw_models]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # CPU Subplot
    x = np.arange(len(fmt_names))
    width = 0.35
    ax1.bar(x - width/2, avg_cpu, width, label='Average CPU %', color='#74c476')
    ax1.bar(x + width/2, max_cpu, width, label='Maximum CPU %', color='#238b45')
    ax1.set_ylabel('CPU Utilization (%)', fontsize=11, fontweight='bold')
    ax1.set_title('CPU Utilization Comparison', fontsize=13, fontweight='bold', pad=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(fmt_names, rotation=25, ha="right", fontsize=9, fontweight='bold')
    ax1.legend(loc='upper left', fontsize=10)

    # RAM Subplot
    ax2.bar(x - width/2, avg_ram, width, label='Average RAM (MB)', color='#fdae6b')
    ax2.bar(x + width/2, max_ram, width, label='Maximum RAM (MB)', color='#e6550d')
    ax2.set_ylabel('RAM Consumption (MB)', fontsize=11, fontweight='bold')
    ax2.set_title('RAM Consumption Comparison', fontsize=13, fontweight='bold', pad=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels(fmt_names, rotation=25, ha="right", fontsize=9, fontweight='bold')
    ax2.legend(loc='lower right', fontsize=10)

    plt.suptitle("Hardware Resource Consumption Analysis", fontsize=15, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(resource_plot_path, dpi=300)
    plt.close()

    # Print strict JSON response
    output_json = {
        "roc_plot_path": roc_plot_path,
        "cm_plot_path": cm_plot_path,
        "performance_plot_path": performance_plot_path,
        "time_plot_path": time_plot_path,
        "resource_plot_path": resource_plot_path,
        "results_json_path": results_json_path,
        "roc_json_path": roc_json_path
    }

    print("<<<JSON_START>>>")
    print(json.dumps(output_json, indent=2))
    print("<<<JSON_END>>>")

if __name__ == "__main__":
    main()
