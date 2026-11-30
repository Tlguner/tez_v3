import json
import os
import re
import sys
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

# Set non-interactive backend for matplotlib
plt.switch_backend("Agg")

# Set global matplotlib parameters for clean academic style
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8


def sanitize_filename(name):
    """Sanitizes model names into short alphanumeric strings for file naming."""
    clean = re.sub(r"[^\w]", "_", name)
    clean = re.sub(r"_+", "_", clean).strip("_")
    return clean


def format_model_name(raw_name):
    """Formats model names to include structural details for composite and AI models."""
    name_mapping = {
        "lstm": "LSTM",
        "bilstm": "BiLSTM",
        "gru": "GRU",
        "cnn": "CNN (1D)",
        "hybrid": "hybrid (Conv1D + Dense)",
        "text_cnn": "TextCNN (Multi-Filter Conv1D)",
        "stacked_lstm": "Stacked LSTM",
        "cnn_lstm": "CNN-LSTM",
        "auto_model": "auto_model (BiGRU + MultiheadAttention)",
    }
    return name_mapping.get(raw_name, raw_name)


def main():
    # Setup paths
    y_test_path = "C:/TU/deu/tez_v3/thesis_pipeline/DL/runs/run_D1_DL_2026-11-29_20-11-28/y_test.npy"
    models_dir = "C:/TU/deu/tez_v3/thesis_pipeline/DL/runs/run_D1_DL_2026-11-29_20-11-28/models"
    roc_json_path = "C:/TU/deu/tez_v3/thesis_pipeline/DL/runs/run_D1_DL_2026-11-29_20-11-28/roc_curve_data.json"
    results_json_path = "C:/TU/deu/tez_v3/thesis_pipeline/DL/runs/run_D1_DL_2026-11-29_20-11-28/auto_ML_results.json"

    roc_plot_path = "C:/TU/deu/tez_v3/thesis_pipeline/DL/runs/run_D1_DL_2026-11-29_20-11-28/roc_curve.png"
    cm_plot_path = "C:/TU/deu/tez_v3/thesis_pipeline/DL/runs/run_D1_DL_2026-11-29_20-11-28/confusion_matrix.png"
    performance_plot_path = (
        "C:/TU/deu/tez_v3/thesis_pipeline/plots/model_performance_comparison.png"
    )
    time_plot_path = "C:/TU/deu/tez_v3/thesis_pipeline/plots/model_training_time_comparison.png"
    resource_plot_path = "C:/TU/deu/tez_v3/thesis_pipeline/DL/runs/run_D1_DL_2026-11-29_20-11-28/model_resource_comparison.png"

    trained_models = [
        "lstm",
        "bilstm",
        "gru",
        "cnn",
        "hybrid",
        "text_cnn",
        "stacked_lstm",
        "cnn_lstm",
        "auto_model",
    ]

    training_metrics = {
        "lstm": {
            "seed": 42,
            "accuracy": 0.962318,
            "precision": 0.947449,
            "recall": 0.951798,
            "f1": 0.949618,
            "time_s": 14.3004,
            "avg_cpu_percent": 115.54,
            "max_cpu_percent": 1622.6,
            "avg_ram_mb": 1741.38,
            "max_ram_mb": 1748.79,
            "peak_vram_mb": 2572.43,
            "description": (
                "embedding: Embedding(15000, 128) -> lstm: LSTM(hidden=128,"
                " layers=1, bidirectional=False) -> dropout:"
                " Dropout(p=0.1185801650879991) -> fc: Linear(128, 1) ->"
                " sigmoid: Sigmoid | lr=0.0037183641805732083, units=128,"
                " dropout_rate=0.1185801650879991"
            ),
        },
        "bilstm": {
            "seed": 42,
            "accuracy": 0.962033,
            "precision": 0.932253,
            "recall": 0.96863,
            "f1": 0.950094,
            "time_s": 16.5238,
            "avg_cpu_percent": 124.82,
            "max_cpu_percent": 1602.6,
            "avg_ram_mb": 1788.03,
            "max_ram_mb": 1788.84,
            "peak_vram_mb": 3590.55,
            "description": (
                "embedding: Embedding(15000, 128) -> bilstm: LSTM(hidden=128,"
                " layers=1, bidirectional=True) -> dropout:"
                " Dropout(p=0.3115036332279534) -> fc: Linear(256, 1) ->"
                " sigmoid: Sigmoid | lr=0.006178432004308182, units=128,"
                " dropout_rate=0.3115036332279534"
            ),
        },
        "gru": {
            "seed": 42,
            "accuracy": 0.978019,
            "precision": 0.968037,
            "recall": 0.973221,
            "f1": 0.970622,
            "time_s": 7.4042,
            "avg_cpu_percent": 136.23,
            "max_cpu_percent": 1909.7,
            "avg_ram_mb": 1788.37,
            "max_ram_mb": 1788.93,
            "peak_vram_mb": 2071.62,
            "description": (
                "embedding: Embedding(15000, 128) -> gru: GRU(hidden=128,"
                " layers=1, bidirectional=False) -> dropout:"
                " Dropout(p=0.37886235933603785) -> fc: Linear(128, 1) ->"
                " sigmoid: Sigmoid | lr=0.009805035004450208, units=128,"
                " dropout_rate=0.37886235933603785"
            ),
        },
        "cnn": {
            "seed": 42,
            "accuracy": 0.977162,
            "precision": 0.983452,
            "recall": 0.954858,
            "f1": 0.968944,
            "time_s": 4.425,
            "avg_cpu_percent": 141.79,
            "max_cpu_percent": 1582.3,
            "avg_ram_mb": 1788.18,
            "max_ram_mb": 1789.0,
            "peak_vram_mb": 461.85,
            "description": (
                "embedding: Embedding(15000, 128) -> conv: Conv1d(in=128,"
                " out=128, kernel_size=5) -> relu: ReLU -> pool:"
                " AdaptiveMaxPool1d -> dropout: Dropout(p=0.2) -> fc:"
                " Linear(128, 1) -> sigmoid: Sigmoid | lr=0.008681223927448451,"
                " filters=128, kernel_size=5"
            ),
        },
        "hybrid": {
            "seed": 42,
            "accuracy": 0.974593,
            "precision": 0.962766,
            "recall": 0.969396,
            "f1": 0.966069,
            "time_s": 4.4713,
            "avg_cpu_percent": 143.61,
            "max_cpu_percent": 1582.3,
            "avg_ram_mb": 1786.42,
            "max_ram_mb": 1787.83,
            "peak_vram_mb": 461.93,
            "description": (
                "embedding: Embedding(15000, 128) -> conv: Conv1d(in=128,"
                " out=128, kernel_size=5) -> relu1: ReLU -> pool:"
                " AdaptiveMaxPool1d -> fc1: Linear(128, 32) -> relu2: ReLU ->"
                " dropout: Dropout(p=0.36850754592708684) -> fc2: Linear(32, 1)"
                " -> sigmoid: Sigmoid | lr=0.0064465231834631076, filters=128,"
                " units=32, dropout_rate=0.36850754592708684"
            ),
        },
        "text_cnn": {
            "seed": 42,
            "accuracy": 0.969455,
            "precision": 0.949775,
            "recall": 0.969396,
            "f1": 0.959485,
            "time_s": 5.1234,
            "avg_cpu_percent": 139.11,
            "max_cpu_percent": 1903.0,
            "avg_ram_mb": 1789.32,
            "max_ram_mb": 1795.38,
            "peak_vram_mb": 412.04,
            "description": (
                "embedding: Embedding(15000, 128) -> conv1: Conv1d(in=128,"
                " out=32, kernel_size=3) -> conv2: Conv1d(in=128, out=32,"
                " kernel_size=4) -> conv3: Conv1d(in=128, out=32, kernel_size=5)"
                " -> relu: ReLU -> pool: AdaptiveMaxPool1d -> dropout:"
                " Dropout(p=0.11361780238356653) -> fc: Linear(96, 1) ->"
                " sigmoid: Sigmoid | lr=0.007920904127212712, filters=32,"
                " dropout_rate=0.11361780238356653"
            ),
        },
        "stacked_lstm": {
            "seed": 42,
            "accuracy": 0.948615,
            "precision": 0.926571,
            "recall": 0.936496,
            "f1": 0.931507,
            "time_s": 16.5547,
            "avg_cpu_percent": 123.45,
            "max_cpu_percent": 1990.9,
            "avg_ram_mb": 1788.38,
            "max_ram_mb": 1789.21,
            "peak_vram_mb": 2589.83,
            "description": (
                "embedding: Embedding(15000, 128) -> lstm: LSTM(hidden=128,"
                " layers=2, bidirectional=False) -> dropout:"
                " Dropout(p=0.17394178221021084) -> fc: Linear(128, 1) ->"
                " sigmoid: Sigmoid | lr=0.0021137059440645744, units=128,"
                " dropout_rate=0.17394178221021084"
            ),
        },
        "cnn_lstm": {
            "seed": 42,
            "accuracy": 0.976021,
            "precision": 0.968582,
            "recall": 0.9671,
            "f1": 0.967841,
            "time_s": 5.4821,
            "avg_cpu_percent": 140.42,
            "max_cpu_percent": 1984.1,
            "avg_ram_mb": 1789.09,
            "max_ram_mb": 1796.06,
            "peak_vram_mb": 847.63,
            "description": (
                "embedding: Embedding(15000, 128) -> conv: Conv1d(in=128,"
                " out=64, kernel_size=5) -> relu: ReLU -> maxpool: MaxPool1d ->"
                " lstm: LSTM(hidden=64, layers=1, bidirectional=False) ->"
                " dropout: Dropout(p=0.2) -> fc: Linear(64, 1) -> sigmoid:"
                " Sigmoid | lr=0.00869614241329, filters=64, units=64"
            ),
        },
        "auto_model": {
            "seed": 42,
            "accuracy": 0.976591,
            "precision": 0.97964,
            "recall": 0.957154,
            "f1": 0.968266,
            "time_s": 18.2177,
            "avg_cpu_percent": 136.55,
            "max_cpu_percent": 1542.5,
            "avg_ram_mb": 1793.39,
            "max_ram_mb": 1798.99,
            "peak_vram_mb": 3207.35,
            "description": (
                "embedding: Embedding(15000, 128) -> gru: GRU(hidden=64,"
                " layers=1, bidirectional=True) -> attn:"
                " MultiheadAttention(embed_dim=128, num_heads=4) -> pool:"
                " AdaptiveMaxPool1d -> fc1: Linear(128, 64) -> relu: ReLU ->"
                " dropout: Dropout(p=0.10718475024592805) -> fc2: Linear(64, 1)"
                " -> sigmoid: Sigmoid | lr=0.00869614241329, units=64,"
                " num_heads=4, dropout_rate=0.10718475024592805 AutoModel"
                " integrates multi-head self-attention with sequence modelling"
                " to capture global context and long-range semantic"
                " dependencies crucial for phishing email detection."
            ),
        },
    }

    # Verify input paths
    if not os.path.exists(y_test_path):
        raise FileNotFoundError(f"y_test file not found: {y_test_path}")

    y_test = np.ravel(np.load(y_test_path)).astype(int)
    run_dir = os.path.dirname(os.path.abspath(models_dir))
    pred_dir = os.path.join(run_dir, "predictions")

    # Check seed_results.json if available
    seed_results_path = os.path.join(run_dir, "seed_results.json")
    seed_data = None
    if os.path.exists(seed_results_path):
        with open(seed_results_path, "r", encoding="utf-8") as f:
            seed_data = json.load(f)

    # Process model predictions
    results_summary = {}
    roc_data = {}
    model_predictions = {}
    model_probas = {}
    formatted_names = {}

    for raw_name in trained_models:
        pred_file = os.path.join(pred_dir, f"{raw_name}_seed42.npz")
        if not os.path.exists(pred_file):
            raise FileNotFoundError(
                f"Prediction file for '{raw_name}' not found: {pred_file}"
            )

        data = np.load(pred_file)
        pred = np.ravel(data["pred"]).astype(int)
        proba = np.ravel(data["proba"]).astype(float)

        if len(pred) != len(y_test):
            raise ValueError(
                f"Length mismatch for model '{raw_name}': pred length"
                f" ({len(pred)}) != y_test length ({len(y_test)})"
            )

        fmt_name = format_model_name(raw_name)
        formatted_names[raw_name] = fmt_name
        model_predictions[raw_name] = pred
        model_probas[raw_name] = proba

        acc = float(accuracy_score(y_test, pred))
        prec = float(precision_score(y_test, pred, zero_division=0))
        rec = float(recall_score(y_test, pred, zero_division=0))
        f1 = float(f1_score(y_test, pred, zero_division=0))

        fpr, tpr, _ = roc_curve(y_test, proba)
        auc_val = float(roc_auc_score(y_test, proba))

        roc_data[fmt_name] = {
            "fpr": [float(x) for x in fpr],
            "tpr": [float(x) for x in tpr],
            "auc": auc_val,
        }

        m_info = training_metrics.get(raw_name, {})
        entry = {
            "model_name": fmt_name,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "auc": auc_val,
            "time_s": float(m_info.get("time_s", 0.0)),
            "avg_cpu_percent": float(m_info.get("avg_cpu_percent", 0.0)),
            "max_cpu_percent": float(m_info.get("max_cpu_percent", 0.0)),
            "avg_ram_mb": float(m_info.get("avg_ram_mb", 0.0)),
            "max_ram_mb": float(m_info.get("max_ram_mb", 0.0)),
            "description": str(m_info.get("description", "")),
        }

        if seed_data is not None:
            metrics_mean_std = seed_data.get("metrics_mean_std", {})
            if raw_name not in metrics_mean_std:
                raise KeyError(
                    f"Model '{raw_name}' not found in seed_results.json"
                    " metrics_mean_std"
                )
            m_stats = metrics_mean_std[raw_name]
            entry["accuracy_mean"] = float(m_stats["accuracy"][0])
            entry["accuracy_std"] = float(m_stats["accuracy"][1])
            entry["f1_mean"] = float(m_stats["f1"][0])
            entry["f1_std"] = float(m_stats["f1"][1])
            entry["precision_mean"] = float(m_stats["precision"][0])
            entry["precision_std"] = float(m_stats["precision"][1])
            entry["recall_mean"] = float(m_stats["recall"][0])
            entry["recall_std"] = float(m_stats["recall"][1])

        results_summary[fmt_name] = entry

    # Save JSON files
    os.makedirs(os.path.dirname(results_json_path), exist_ok=True)
    with open(results_json_path, "w", encoding="utf-8") as f:
        json.dump(results_summary, f, indent=2)

    os.makedirs(os.path.dirname(roc_json_path), exist_ok=True)
    with open(roc_json_path, "w", encoding="utf-8") as f:
        json.dump(roc_data, f, indent=2)

    # Color palette
    colors = sns.color_palette("tab10", len(trained_models))

    # --- 1. ROC Curve Plot ---
    plt.figure(figsize=(9, 7))
    for idx, raw_name in enumerate(trained_models):
        fmt_name = formatted_names[raw_name]
        r_data = roc_data[fmt_name]
        plt.plot(
            r_data["fpr"],
            r_data["tpr"],
            label=f"{fmt_name} (AUC = {r_data['auc']:.4f})",
            linewidth=1.8,
            color=colors[idx],
        )

    plt.plot(
        [0, 1], [0, 1], "k--", label="Random Classifier (AUC = 0.5000)", lw=1.2
    )
    plt.xlim([-0.01, 1.01])
    plt.ylim([-0.01, 1.01])
    plt.xlabel("False Positive Rate (FPR)", fontsize=12)
    plt.ylabel("True Positive Rate (TPR)", fontsize=12)
    plt.title("Receiver Operating Characteristic (ROC) Curves", fontsize=14, pad=12)
    plt.legend(loc="lower right", fontsize=9, frameon=True, facecolor="white", edgecolor="none")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    os.makedirs(os.path.dirname(roc_plot_path), exist_ok=True)
    plt.savefig(roc_plot_path, dpi=300)
    plt.close()

    # --- 2. Combined Confusion Matrix Plot ---
    n_models = len(trained_models)
    ncols = 3
    nrows = (n_models + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 4.5 * nrows))
    axes = axes.flatten()

    for idx, raw_name in enumerate(trained_models):
        ax = axes[idx]
        fmt_name = formatted_names[raw_name]
        pred = model_predictions[raw_name]

        cm = confusion_matrix(y_test, pred)
        cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

        annot_labels = np.array(
            [
                [
                    f"{cm[i, j]}\n({cm_norm[i, j]:.1%})"
                    for j in range(2)
                ]
                for i in range(2)
            ]
        )

        sns.heatmap(
            cm_norm,
            annot=annot_labels,
            fmt="",
            cmap="Blues",
            cbar=True,
            vmin=0.0,
            vmax=1.0,
            ax=ax,
            xticklabels=["Safe", "Phishing"],
            yticklabels=["Safe", "Phishing"],
            annot_kws={"size": 11, "weight": "bold"},
        )
        ax.grid(False)
        ax.set_title(fmt_name, fontsize=12, pad=8, weight="bold")
        ax.set_xlabel("Predicted Label", fontsize=10)
        ax.set_ylabel("True Label", fontsize=10)

    # Turn off extra subplots if n_models < len(axes)
    for i in range(n_models, len(axes)):
        fig.delaxes(axes[i])

    plt.suptitle("Confusion Matrix Comparison Across Models", fontsize=16, y=0.995, weight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    os.makedirs(os.path.dirname(cm_plot_path), exist_ok=True)
    plt.savefig(cm_plot_path, dpi=300)
    plt.close()

    # --- 2b. Individual Confusion Matrices ---
    cm_dir = os.path.dirname(cm_plot_path)
    for raw_name in trained_models:
        clean_name = sanitize_filename(raw_name)
        indiv_path = os.path.join(cm_dir, f"confusion_matrix_{clean_name}.png")

        fig, ax = plt.subplots(figsize=(6, 5))
        pred = model_predictions[raw_name]
        fmt_name = formatted_names[raw_name]

        cm = confusion_matrix(y_test, pred)
        cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

        annot_labels = np.array(
            [
                [
                    f"{cm[i, j]}\n({cm_norm[i, j]:.1%})"
                    for j in range(2)
                ]
                for i in range(2)
            ]
        )

        sns.heatmap(
            cm_norm,
            annot=annot_labels,
            fmt="",
            cmap="Blues",
            cbar=True,
            vmin=0.0,
            vmax=1.0,
            ax=ax,
            xticklabels=["Safe", "Phishing"],
            yticklabels=["Safe", "Phishing"],
            annot_kws={"size": 12, "weight": "bold"},
        )
        ax.grid(False)
        ax.set_title(f"Confusion Matrix: {fmt_name}", fontsize=13, pad=10, weight="bold")
        ax.set_xlabel("Predicted Label", fontsize=11)
        ax.set_ylabel("True Label", fontsize=11)
        plt.tight_layout()
        plt.savefig(indiv_path, dpi=300)
        plt.close()

    # --- 3. Model Performance Comparison Bar Chart ---
    labels = [formatted_names[m] for m in trained_models]
    accs = [results_summary[l]["accuracy"] for l in labels]
    f1s = [results_summary[l]["f1_score"] for l in labels]
    precs = [results_summary[l]["precision"] for l in labels]
    recs = [results_summary[l]["recall"] for l in labels]

    x = np.arange(len(labels))
    width = 0.2

    plt.figure(figsize=(14, 7))
    plt.bar(x - 1.5 * width, accs, width, label="Accuracy", color="#1f77b4")
    plt.bar(x - 0.5 * width, precs, width, label="Precision", color="#ff7f0e")
    plt.bar(x + 0.5 * width, recs, width, label="Recall", color="#2ca02c")
    plt.bar(x + 1.5 * width, f1s, width, label="F1-Score", color="#d62728")

    plt.ylabel("Score", fontsize=12)
    plt.title("Performance Metrics Comparison Across Models", fontsize=14, pad=12)
    plt.xticks(x, labels, rotation=25, ha="right", fontsize=10)
    plt.ylim([0.85, 1.0])
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(True, axis="y", linestyle=":", alpha=0.6)
    plt.tight_layout()
    os.makedirs(os.path.dirname(performance_plot_path), exist_ok=True)
    plt.savefig(performance_plot_path, dpi=300)
    plt.close()

    # --- 4. Training Time Comparison Chart ---
    times = [training_metrics[m]["time_s"] for m in trained_models]

    plt.figure(figsize=(11, 6))
    bars = plt.bar(
        labels, times, color=sns.color_palette("viridis", len(labels)), width=0.55
    )
    plt.ylabel("Training Time (seconds)", fontsize=12)
    plt.title("Model Training Time Comparison", fontsize=14, pad=12)
    plt.xticks(rotation=25, ha="right", fontsize=10)
    plt.grid(True, axis="y", linestyle=":", alpha=0.6)

    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + 0.3,
            f"{height:.2f}s",
            ha="center",
            va="bottom",
            fontsize=9.5,
        )

    plt.ylim([0, max(times) * 1.15])
    plt.tight_layout()
    os.makedirs(os.path.dirname(time_plot_path), exist_ok=True)
    plt.savefig(time_plot_path, dpi=300)
    plt.close()

    # --- 5. Hardware Resource Consumption Plot ---
    avg_cpu = [training_metrics[m]["avg_cpu_percent"] for m in trained_models]
    max_cpu = [training_metrics[m]["max_cpu_percent"] for m in trained_models]
    avg_ram = [training_metrics[m]["avg_ram_mb"] for m in trained_models]
    max_ram = [training_metrics[m]["max_ram_mb"] for m in trained_models]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # CPU Utilization Subplot
    x_res = np.arange(len(labels))
    w_res = 0.35

    ax1.bar(
        x_res - w_res / 2,
        avg_cpu,
        w_res,
        label="Average CPU (%)",
        color="#3498db",
    )
    ax1.bar(
        x_res + w_res / 2,
        max_cpu,
        w_res,
        label="Maximum CPU (%)",
        color="#e74c3c",
    )
    ax1.set_ylabel("CPU Percentage (%)", fontsize=11)
    ax1.set_title("CPU Utilization", fontsize=13, pad=10)
    ax1.set_xticks(x_res)
    ax1.set_xticklabels(labels, rotation=30, ha="right", fontsize=9.5)
    ax1.legend(loc="upper left", fontsize=10)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.6)

    # RAM Utilization Subplot
    ax2.bar(
        x_res - w_res / 2,
        avg_ram,
        w_res,
        label="Average RAM (MB)",
        color="#2ecc71",
    )
    ax2.bar(
        x_res + w_res / 2,
        max_ram,
        w_res,
        label="Maximum RAM (MB)",
        color="#9b59b6",
    )
    ax2.set_ylabel("RAM Usage (MB)", fontsize=11)
    ax2.set_title("RAM Utilization", fontsize=13, pad=10)
    ax2.set_xticks(x_res)
    ax2.set_xticklabels(labels, rotation=30, ha="right", fontsize=9.5)
    ax2.legend(loc="lower right", fontsize=10)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.6)

    # Dynamically set y limits with margin
    ax1.set_ylim([0, max(max_cpu) * 1.12])
    min_ram = min(avg_ram) * 0.95
    max_ram_val = max(max_ram) * 1.05
    ax2.set_ylim([min_ram, max_ram_val])

    plt.suptitle("Hardware Resource Consumption Comparison", fontsize=15, weight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(resource_plot_path), exist_ok=True)
    plt.savefig(resource_plot_path, dpi=300)
    plt.close()

    # Output JSON summary block to stdout
    output = {
        "roc_plot_path": roc_plot_path,
        "cm_plot_path": cm_plot_path,
        "performance_plot_path": performance_plot_path,
        "time_plot_path": time_plot_path,
        "resource_plot_path": resource_plot_path,
        "results_json_path": results_json_path,
        "roc_json_path": roc_json_path,
    }

    print("<<<JSON_START>>>")
    print(json.dumps(output, indent=2))
    print("<<<JSON_END>>>")


if __name__ == "__main__":
    main()
