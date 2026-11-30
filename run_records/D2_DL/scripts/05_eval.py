import json
import os
import re
import sys
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

# Set non-interactive backend for matplotlib
plt.switch_backend("Agg")

# ---------------------------------------------------------
# Configuration & Inputs
# ---------------------------------------------------------
RUN_DIR = "C:/TU/deu/tez_v3/thesis_pipeline/DL/runs/run_D2_DL_2026-11-30_13-19-15"
TEST_LABELS_PATH = os.path.join(RUN_DIR, "y_test.npy")
MODELS_DIR = os.path.join(RUN_DIR, "models")
PREDICTIONS_DIR = os.path.join(RUN_DIR, "predictions")
SEED_RESULTS_PATH = os.path.join(RUN_DIR, "seed_results.json")

ROC_PLOT_PATH = os.path.join(RUN_DIR, "roc_curve.png")
CM_PLOT_PATH = os.path.join(RUN_DIR, "confusion_matrix.png")
PERFORMANCE_PLOT_PATH = os.path.join(
    RUN_DIR, "model_performance_comparison.png"
)
TIME_PLOT_PATH = os.path.join(
    RUN_DIR, "model_training_time_comparison.png"
)
RESOURCE_PLOT_PATH = os.path.join(RUN_DIR, "model_resource_comparison.png")
RESULTS_JSON_PATH = os.path.join(RUN_DIR, "auto_ML_results.json")
ROC_JSON_PATH = os.path.join(RUN_DIR, "roc_curve_data.json")

TRAINED_MODELS = [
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

TRAINING_METRICS = {
    "lstm": {
        "seed": 42,
        "accuracy": 0.983857,
        "precision": 0.983578,
        "recall": 0.985529,
        "f1": 0.984553,
        "time_s": 54.4289,
        "avg_cpu_percent": 1617.33,
        "max_cpu_percent": 2160.9,
        "avg_ram_mb": 2143.75,
        "max_ram_mb": 2150.47,
        "avg_ram_private_mb": 8953.48,
        "max_ram_private_mb": 9261.07,
        "peak_vram_mb": 2589.5854,
        "description": "embedding: Embedding(15000, 128) -> lstm: LSTM(hidden=128, layers=1, bidirectional=False) -> dropout: Dropout(p=0.2978577205688217) -> fc: Linear(in=128, out=1) -> sigmoid: Sigmoid | lr=0.0021573048437623916, units=128, dropout_rate=0.2978577205688217",
    },
    "bilstm": {
        "seed": 42,
        "accuracy": 0.986598,
        "precision": 0.984449,
        "recall": 0.989964,
        "f1": 0.987199,
        "time_s": 122.2201,
        "avg_cpu_percent": 1610.88,
        "max_cpu_percent": 2207.9,
        "avg_ram_mb": 2143.66,
        "max_ram_mb": 2150.9,
        "avg_ram_private_mb": 10993.52,
        "max_ram_private_mb": 11376.37,
        "peak_vram_mb": 3606.2769,
        "description": "embedding: Embedding(15000, 128) -> lstm: LSTM(hidden=128, layers=1, bidirectional=True) -> dropout: Dropout(p=0.2978577205688217) -> fc: Linear(in=256, out=1) -> sigmoid: Sigmoid | lr=0.00877790763301292, units=128, dropout_rate=0.2978577205688217",
    },
    "gru": {
        "seed": 42,
        "accuracy": 0.98934,
        "precision": 0.986778,
        "recall": 0.992881,
        "f1": 0.98982,
        "time_s": 25.6523,
        "avg_cpu_percent": 1613.53,
        "max_cpu_percent": 2160.9,
        "avg_ram_mb": 2150.76,
        "max_ram_mb": 2150.9,
        "avg_ram_private_mb": 8258.47,
        "max_ram_private_mb": 8588.83,
        "peak_vram_mb": 2088.8887,
        "description": "embedding: Embedding(15000, 128) -> gru: GRU(hidden=128, layers=1, bidirectional=False) -> dropout: Dropout(p=0.3978643597802941) -> fc: Linear(in=128, out=1) -> sigmoid: Sigmoid | lr=0.004074808904566704, units=128, dropout_rate=0.3978643597802941",
    },
    "cnn": {
        "seed": 42,
        "accuracy": 0.988304,
        "precision": 0.987092,
        "recall": 0.990547,
        "f1": 0.988816,
        "time_s": 22.3399,
        "avg_cpu_percent": 1600.65,
        "max_cpu_percent": 2094.4,
        "avg_ram_mb": 2142.57,
        "max_ram_mb": 2149.73,
        "avg_ram_private_mb": 5024.52,
        "max_ram_private_mb": 5051.44,
        "peak_vram_mb": 476.6875,
        "description": "embedding: Embedding(15000, 128) -> conv: Conv1d(in=128, out=128, k=3) -> relu: ReLU -> pool: AdaptiveMaxPool1d -> dropout: Dropout(p=0.2) -> fc: Linear(in=128, out=1) -> sigmoid: Sigmoid | lr=0.003178622761465838, filters=128, kernel_size=3",
    },
    "hybrid": {
        "seed": 42,
        "accuracy": 0.989766,
        "precision": 0.98792,
        "recall": 0.992531,
        "f1": 0.99022,
        "time_s": 19.405,
        "avg_cpu_percent": 1608.45,
        "max_cpu_percent": 2160.9,
        "avg_ram_mb": 2143.02,
        "max_ram_mb": 2143.18,
        "avg_ram_private_mb": 4975.3,
        "max_ram_private_mb": 5004.61,
        "peak_vram_mb": 477.5181,
        "description": "embedding: Embedding(15000, 128) -> conv: Conv1d(in=128, out=128, k=5) -> relu: ReLU -> pool: AdaptiveMaxPool1d -> fc1: Linear(in=128, out=32) -> dropout: Dropout(p=0.3777055006273828) -> fc2: Linear(in=32, out=1) -> sigmoid: Sigmoid | lr=0.00783292111456839, filters=128, units=32, dropout_rate=0.3777055006273828",
    },
    "text_cnn": {
        "seed": 42,
        "accuracy": 0.987695,
        "precision": 0.987531,
        "recall": 0.988914,
        "f1": 0.988222,
        "time_s": 41.849,
        "avg_cpu_percent": 1615.82,
        "max_cpu_percent": 2173.9,
        "avg_ram_mb": 2143.27,
        "max_ram_mb": 2150.75,
        "avg_ram_private_mb": 5076.92,
        "max_ram_private_mb": 5112.59,
        "peak_vram_mb": 480.1348,
        "description": "embedding: Embedding(15000, 128) -> conv1: Conv1d(in=128, out=128, k=3) -> conv2: Conv1d(in=128, out=128, k=4) -> conv3: Conv1d(in=128, out=128, k=5) -> relu: ReLU -> pool: AdaptiveMaxPool1d -> dropout: Dropout(p=0.1185801650879991) -> fc: Linear(in=384, out=1) -> sigmoid: Sigmoid | lr=0.0037183641805732083, filters=128, dropout_rate=0.1185801650879991",
    },
    "stacked_lstm": {
        "seed": 42,
        "accuracy": 0.981238,
        "precision": 0.982479,
        "recall": 0.981561,
        "f1": 0.98202,
        "time_s": 122.4845,
        "avg_cpu_percent": 1611.04,
        "max_cpu_percent": 2207.9,
        "avg_ram_mb": 2144.69,
        "max_ram_mb": 2152.41,
        "avg_ram_private_mb": 9400.52,
        "max_ram_private_mb": 9665.16,
        "peak_vram_mb": 2607.1533,
        "description": "embedding: Embedding(15000, 128) -> lstm: LSTM(hidden=128, layers=2, bidirectional=False) -> dropout: Dropout(p=0.28242799368681437) -> fc: Linear(in=128, out=1) -> sigmoid: Sigmoid | lr=0.0016738085788752138, units=128, dropout_rate=0.28242799368681437",
    },
    "cnn_lstm": {
        "seed": 42,
        "accuracy": 0.985685,
        "precision": 0.981178,
        "recall": 0.991598,
        "f1": 0.98636,
        "time_s": 23.1726,
        "avg_cpu_percent": 1604.23,
        "max_cpu_percent": 2160.9,
        "avg_ram_mb": 2144.78,
        "max_ram_mb": 2150.11,
        "avg_ram_private_mb": 5259.4,
        "max_ram_private_mb": 5331.96,
        "peak_vram_mb": 477.3604,
        "description": "embedding: Embedding(15000, 128) -> conv: Conv1d(in=128, out=64, k=5) -> relu: ReLU -> pool: MaxPool1d -> lstm: LSTM(hidden=32, layers=1, bidirectional=False) -> dropout: Dropout(p=0.2) -> fc: Linear(in=32, out=1) -> sigmoid: Sigmoid | lr=0.005399484409787433, filters=64, units=32",
    },
    "auto_model": {
        "seed": 42,
        "accuracy": 0.987634,
        "precision": 0.98844,
        "recall": 0.987863,
        "f1": 0.988152,
        "time_s": 92.7242,
        "avg_cpu_percent": 1617.91,
        "max_cpu_percent": 2207.9,
        "avg_ram_mb": 2144.18,
        "max_ram_mb": 2150.66,
        "avg_ram_private_mb": 9270.79,
        "max_ram_private_mb": 9521.89,
        "peak_vram_mb": 3222.6875,
        "description": "embedding: Embedding(15000, 128) -> gru: GRU(hidden=64, layers=1, bidirectional=True) -> attn: MultiheadAttention(embed_dim=128, num_heads=4) -> pool: AdaptiveMaxPool1d -> fc1: Linear(in=128, out=64) -> relu: ReLU -> dropout: Dropout(p=0.10718475024592805) -> fc2: Linear(in=64, out=1) -> sigmoid: Sigmoid | lr=0.00869614241329, units=64, num_heads=4, dropout_rate=0.10718475024592805 -- AutoModel incorporates multi-head self-attention and dense representations to capture long-range contextual dependencies and key lexical patterns, well-suited for identifying subtle phishing and social engineering anomalies in text.",
    },
}


def get_formatted_name(model_name: str) -> str:
    """Format model display names dynamically according to academic conventions."""
    name_map = {
        "lstm": "LSTM",
        "bilstm": "BiLSTM",
        "gru": "GRU",
        "cnn": "CNN",
        "hybrid": "Hybrid (CNN + Dense)",
        "text_cnn": "TextCNN (Multi-Kernel)",
        "stacked_lstm": "Stacked LSTM",
        "cnn_lstm": "CNN-LSTM",
        "auto_model": "AutoModel (BiGRU + Attention)",
    }
    return name_map.get(model_name, model_name)


def main():
    try:
        # 1. Load Test Labels
        if not os.path.exists(TEST_LABELS_PATH):
            raise FileNotFoundError(
                f"Test labels file not found at: {TEST_LABELS_PATH}"
            )
        y_test = np.ravel(np.load(TEST_LABELS_PATH)).astype(int)

        # Load seed results if available
        seed_data = None
        if os.path.exists(SEED_RESULTS_PATH):
            with open(SEED_RESULTS_PATH, "r", encoding="utf-8") as f:
                seed_data = json.load(f)

        model_results = {}
        roc_data = {}

        # 2. Process Model Predictions & Compute Metrics
        for model_key in TRAINED_MODELS:
            pred_file = os.path.join(
                PREDICTIONS_DIR, f"{model_key}_seed42.npz"
            )
            if not os.path.exists(pred_file):
                raise FileNotFoundError(
                    f"Prediction file for model '{model_key}' missing at: {pred_file}"
                )

            data = np.load(pred_file)
            if "pred" not in data or "proba" not in data:
                raise KeyError(
                    f"Prediction file '{pred_file}' must contain 'pred' and 'proba' arrays."
                )

            pred = np.ravel(data["pred"])
            proba = np.ravel(data["proba"])

            if len(pred) != len(y_test):
                raise ValueError(
                    f"Length mismatch for model '{model_key}': pred({len(pred)}) vs y_test({len(y_test)})"
                )

            # Metrics calculation
            acc = float(accuracy_score(y_test, pred))
            prec = float(precision_score(y_test, pred, zero_division=0))
            rec = float(recall_score(y_test, pred, zero_division=0))
            f1 = float(f1_score(y_test, pred, zero_division=0))

            fpr, tpr, _ = roc_curve(y_test, proba)
            roc_auc = float(auc(fpr, tpr))

            formatted_name = get_formatted_name(model_key)
            hw_info = TRAINING_METRICS.get(model_key, {})

            entry = {
                "model_name": formatted_name,
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "f1_score": f1,
                "auc": roc_auc,
                "time_s": hw_info.get("time_s", 0.0),
                "avg_cpu_percent": hw_info.get("avg_cpu_percent", 0.0),
                "max_cpu_percent": hw_info.get("max_cpu_percent", 0.0),
                "avg_ram_mb": hw_info.get("avg_ram_mb", 0.0),
                "max_ram_mb": hw_info.get("max_ram_mb", 0.0),
                "description": hw_info.get("description", ""),
                "_pred": pred,
                "_proba": proba,
                "_fpr": fpr,
                "_tpr": tpr,
                "_raw_key": model_key,
            }

            # Add multi-seed stats if present
            if seed_data is not None:
                metrics_mean_std = seed_data.get("metrics_mean_std", {})
                if model_key not in metrics_mean_std:
                    raise KeyError(
                        f"Model '{model_key}' not found in seed_results.json"
                    )
                m_stats = metrics_mean_std[model_key]
                entry["accuracy_mean"] = float(m_stats["accuracy"][0])
                entry["accuracy_std"] = float(m_stats["accuracy"][1])
                entry["f1_mean"] = float(m_stats["f1"][0])
                entry["f1_std"] = float(m_stats["f1"][1])
                entry["precision_mean"] = float(m_stats["precision"][0])
                entry["precision_std"] = float(m_stats["precision"][1])
                entry["recall_mean"] = float(m_stats["recall"][0])
                entry["recall_std"] = float(m_stats["recall"][1])

            model_results[formatted_name] = entry
            roc_data[formatted_name] = {
                "fpr": fpr.tolist(),
                "tpr": tpr.tolist(),
                "auc": roc_auc,
            }

        # 3. Save JSON Files
        summary_json = {}
        for name, data in model_results.items():
            summary_json[name] = {
                k: v for k, v in data.items() if not k.startswith("_")
            }

        with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as f:
            json.dump(summary_json, f, indent=4)

        with open(ROC_JSON_PATH, "w", encoding="utf-8") as f:
            json.dump(roc_data, f, indent=4)

        # ---------------------------------------------------------
        # PLOT 1: ROC Curve
        # ---------------------------------------------------------
        plt.figure(figsize=(9, 7))
        for name, data in model_results.items():
            plt.plot(
                data["_fpr"],
                data["_tpr"],
                lw=2,
                label=f"{name} (AUC = {data['auc']:.4f})",
            )
        plt.plot(
            [0, 1], [0, 1], color="navy", lw=2, linestyle="--", label="Baseline"
        )
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel("False Positive Rate", fontsize=12)
        plt.ylabel("True Positive Rate", fontsize=12)
        plt.title("Receiver Operating Characteristic (ROC) Curve", fontsize=14)
        plt.legend(loc="lower right", fontsize=10)
        plt.grid(True, linestyle=":", alpha=0.6)
        plt.tight_layout()
        plt.savefig(ROC_PLOT_PATH, dpi=300)
        plt.close()

        # ---------------------------------------------------------
        # PLOT 2: Confusion Matrices
        # ---------------------------------------------------------
        n_models = len(model_results)
        cols = 3
        rows = (n_models + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
        axes = axes.flatten()

        for idx, (name, data) in enumerate(model_results.items()):
            ax = axes[idx]
            cm = confusion_matrix(y_test, data["_pred"])
            cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

            annot_labels = np.array(
                [
                    [f"{cm[i, j]}\n({cm_norm[i, j]:.1%})" for j in range(2)]
                    for i in range(2)
                ]
            )

            sns.heatmap(
                cm_norm,
                annot=annot_labels,
                fmt="",
                cmap="Blues",
                vmin=0.0,
                vmax=1.0,
                cbar=(idx % cols == cols - 1),
                xticklabels=["Safe", "Phishing"],
                yticklabels=["Safe", "Phishing"],
                ax=ax,
            )
            ax.grid(False)
            ax.set_title(name, fontsize=12, fontweight="bold")
            ax.set_xlabel("Predicted Label", fontsize=10)
            ax.set_ylabel("True Label", fontsize=10)

            # Save individual confusion matrix
            clean_name = re.sub(r"[^a-zA-Z0-9_]", "", data["_raw_key"])
            indiv_cm_path = os.path.join(
                os.path.dirname(CM_PLOT_PATH),
                f"confusion_matrix_{clean_name}.png",
            )
            fig_ind, ax_ind = plt.subplots(figsize=(6, 5))
            sns.heatmap(
                cm_norm,
                annot=annot_labels,
                fmt="",
                cmap="Blues",
                vmin=0.0,
                vmax=1.0,
                xticklabels=["Safe", "Phishing"],
                yticklabels=["Safe", "Phishing"],
                ax=ax_ind,
            )
            ax_ind.grid(False)
            ax_ind.set_title(
                f"Confusion Matrix - {name}", fontsize=13, fontweight="bold"
            )
            ax_ind.set_xlabel("Predicted Label", fontsize=11)
            ax_ind.set_ylabel("True Label", fontsize=11)
            plt.tight_layout()
            plt.savefig(indiv_cm_path, dpi=300)
            plt.close(fig_ind)

        # Hide any unused subplots
        for idx in range(n_models, len(axes)):
            fig.delaxes(axes[idx])

        fig.suptitle(
            "Comparative Confusion Matrices", fontsize=16, fontweight="bold"
        )
        plt.tight_layout()
        plt.savefig(CM_PLOT_PATH, dpi=300)
        plt.close()

        # ---------------------------------------------------------
        # PLOT 3: Performance Metrics Comparison Graph
        # ---------------------------------------------------------
        models_list = list(model_results.keys())
        acc_list = [model_results[m]["accuracy"] for m in models_list]
        prec_list = [model_results[m]["precision"] for m in models_list]
        rec_list = [model_results[m]["recall"] for m in models_list]
        f1_list = [model_results[m]["f1_score"] for m in models_list]

        x = np.arange(len(models_list))
        width = 0.2

        fig, ax = plt.subplots(figsize=(14, 7))
        rects1 = ax.bar(
            x - 1.5 * width,
            acc_list,
            width,
            label="Accuracy",
            color="#1f77b4",
        )
        rects2 = ax.bar(
            x - 0.5 * width,
            prec_list,
            width,
            label="Precision",
            color="#ff7f0e",
        )
        rects3 = ax.bar(
            x + 0.5 * width, rec_list, width, label="Recall", color="#2ca02c"
        )
        rects4 = ax.bar(
            x + 1.5 * width, f1_list, width, label="F1-Score", color="#d62728"
        )

        ax.set_ylabel("Score", fontsize=12)
        ax.set_title("Model Performance Comparison", fontsize=14)
        ax.set_xticks(x)
        ax.set_xticklabels(models_list, rotation=30, ha="right", fontsize=10)
        ax.set_ylim([0.90, 1.01])
        ax.legend(loc="lower right", fontsize=11)
        ax.grid(True, axis="y", linestyle=":", alpha=0.6)
        plt.tight_layout()
        plt.savefig(PERFORMANCE_PLOT_PATH, dpi=300)
        plt.close()

        # ---------------------------------------------------------
        # PLOT 4: Training Time Comparison Graph
        # ---------------------------------------------------------
        times = [model_results[m]["time_s"] for m in models_list]

        plt.figure(figsize=(12, 6))
        bars = plt.bar(models_list, times, color="#4c72b0", width=0.55)
        plt.ylabel("Training Time (seconds)", fontsize=12)
        plt.title("Model Training Time Comparison", fontsize=14)
        plt.xticks(rotation=30, ha="right", fontsize=10)
        plt.grid(True, axis="y", linestyle=":", alpha=0.6)

        for bar in bars:
            height = bar.get_height()
            plt.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + (max(times) * 0.01),
                f"{height:.1f}s",
                ha="center",
                va="bottom",
                fontsize=9,
            )

        plt.tight_layout()
        plt.savefig(TIME_PLOT_PATH, dpi=300)
        plt.close()

        # ---------------------------------------------------------
        # PLOT 5: Resource Consumption Graph (CPU & RAM Dual Subplot)
        # ---------------------------------------------------------
        avg_cpu = [model_results[m]["avg_cpu_percent"] for m in models_list]
        max_cpu = [model_results[m]["max_cpu_percent"] for m in models_list]
        avg_ram = [model_results[m]["avg_ram_mb"] for m in models_list]
        max_ram = [model_results[m]["max_ram_mb"] for m in models_list]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

        # CPU Subplot
        rects_cpu1 = ax1.bar(
            x - width / 2,
            avg_cpu,
            width,
            label="Avg CPU %",
            color="#3498db",
        )
        rects_cpu2 = ax1.bar(
            x + width / 2,
            max_cpu,
            width,
            label="Max CPU %",
            color="#e74c3c",
        )
        ax1.set_ylabel("CPU Usage (%)", fontsize=12)
        ax1.set_title(
            "CPU Utilization Comparison", fontsize=13, fontweight="bold"
        )
        ax1.set_xticks(x)
        ax1.set_xticklabels(models_list, rotation=30, ha="right", fontsize=9)
        ax1.legend(loc="upper right", fontsize=10)
        ax1.grid(True, axis="y", linestyle=":", alpha=0.6)

        # RAM Subplot
        rects_ram1 = ax2.bar(
            x - width / 2,
            avg_ram,
            width,
            label="Avg RAM (MB)",
            color="#2ecc71",
        )
        rects_ram2 = ax2.bar(
            x + width / 2,
            max_ram,
            width,
            label="Max RAM (MB)",
            color="#9b59b6",
        )
        ax2.set_ylabel("RAM Usage (MB)", fontsize=12)
        ax2.set_title(
            "RAM Utilization Comparison", fontsize=13, fontweight="bold"
        )
        ax2.set_xticks(x)
        ax2.set_xticklabels(models_list, rotation=30, ha="right", fontsize=9)
        ax2.legend(loc="upper right", fontsize=10)
        ax2.grid(True, axis="y", linestyle=":", alpha=0.6)

        plt.tight_layout()
        plt.savefig(RESOURCE_PLOT_PATH, dpi=300)
        plt.close()

        # ---------------------------------------------------------
        # Final JSON Output to STDOUT
        # ---------------------------------------------------------
        output_payload = {
            "roc_plot_path": ROC_PLOT_PATH,
            "cm_plot_path": CM_PLOT_PATH,
            "performance_plot_path": PERFORMANCE_PLOT_PATH,
            "time_plot_path": TIME_PLOT_PATH,
            "resource_plot_path": RESOURCE_PLOT_PATH,
            "results_json_path": RESULTS_JSON_PATH,
            "roc_json_path": ROC_JSON_PATH,
        }

        print("<<<JSON_START>>>")
        print(json.dumps(output_payload, indent=2))
        print("<<<JSON_END>>>")

    except Exception as e:
        sys.stderr.write(f"Execution Error: {str(e)}\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
