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


def format_detailed_model_name(raw_name, description):
    """Formats raw model names into descriptive strings including underlying architectures."""
    if raw_name == "VotingClassifier":
        return "VotingClassifier (LR + RF + SVC)"
    elif raw_name == "auto_model":
        return "auto_model (HistGradientBoosting)"
    elif raw_name == "hybrid":
        return "Hybrid Model (Ensemble)"
    return raw_name


def clean_filename_identifier(raw_name):
    """Sanitizes model name to keep only alphanumeric characters for Windows MAX_PATH safety."""
    return re.sub(r"[^a-zA-Z0-9_]", "", raw_name)


def main():
    try:
        # Paths setup
        y_test_path = r"C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_18-42-28/y_test.npy"
        models_dir = r"C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_18-42-28/models"
        run_dir = os.path.dirname(os.path.abspath(models_dir))

        roc_json_path = r"C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_18-42-28/roc_curve_data.json"
        results_json_path = r"C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_18-42-28/auto_ML_results.json"
        roc_plot_path = r"C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_18-42-28/roc_curve.png"
        cm_plot_path = r"C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_18-42-28/confusion_matrix.png"
        performance_plot_path = r"C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_18-42-28/model_performance_comparison.png"
        time_plot_path = r"C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_18-42-28/model_training_time_comparison.png"
        resource_plot_path = r"C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_18-42-28/model_resource_comparison.png"

        trained_models = [
            "LogisticRegression",
            "MultinomialNB",
            "GaussianNB",
            "RandomForestClassifier",
            "LinearSVC",
            "SGDClassifier",
            "VotingClassifier",
            "auto_model",
        ]

        metrics_data = {
            "LogisticRegression": {
                "seed": 42,
                "accuracy": 0.98059,
                "precision": 0.97912,
                "recall": 0.96863,
                "f1": 0.97385,
                "time_s": 0.3404,
                "avg_cpu_percent": 108.17,
                "max_cpu_percent": 151.2,
                "avg_ram_mb": 204.88,
                "max_ram_mb": 210.71,
                "avg_ram_private_mb": 1648.07,
                "max_ram_private_mb": 1653.91,
                "description": (
                    "LogisticRegression with tuned parameters {'C': 67.1581131106993, 'solver':"
                    " 'liblinear'}"
                ),
            },
            "MultinomialNB": {
                "seed": 42,
                "accuracy": 0.97031,
                "precision": 0.974,
                "recall": 0.94568,
                "f1": 0.95963,
                "time_s": 0.007,
                "avg_cpu_percent": 24.8,
                "max_cpu_percent": 24.8,
                "avg_ram_mb": 176.22,
                "max_ram_mb": 176.22,
                "avg_ram_private_mb": 1619.11,
                "max_ram_private_mb": 1619.11,
                "description": (
                    "MultinomialNB with tuned parameters {'alpha': 0.02795971782466298}"
                ),
            },
            "GaussianNB": {
                "seed": 42,
                "accuracy": 0.96118,
                "precision": 0.92957,
                "recall": 0.9694,
                "f1": 0.94906,
                "time_s": 1.1582,
                "avg_cpu_percent": 114.72,
                "max_cpu_percent": 151.2,
                "avg_ram_mb": 2114.46,
                "max_ram_mb": 2833.45,
                "avg_ram_private_mb": 3702.86,
                "max_ram_private_mb": 4301.45,
                "description": (
                    "GaussianNB with tuned parameters {'var_smoothing': 0.0016915253121838163}"
                ),
            },
            "RandomForestClassifier": {
                "seed": 42,
                "accuracy": 0.96746,
                "precision": 0.96348,
                "recall": 0.94874,
                "f1": 0.95605,
                "time_s": 1.7317,
                "avg_cpu_percent": 2261.36,
                "max_cpu_percent": 3521.8,
                "avg_ram_mb": 237.15,
                "max_ram_mb": 259.82,
                "avg_ram_private_mb": 1683.38,
                "max_ram_private_mb": 1706.55,
                "description": (
                    "RandomForestClassifier with tuned parameters {'n_estimators': 350, 'max_depth':"
                    " 44, 'min_samples_split': 17}"
                ),
            },
            "LinearSVC": {
                "seed": 42,
                "accuracy": 0.97973,
                "precision": 0.97759,
                "recall": 0.96787,
                "f1": 0.9727,
                "time_s": 0.1549,
                "avg_cpu_percent": 116.93,
                "max_cpu_percent": 151.2,
                "avg_ram_mb": 208.03,
                "max_ram_mb": 219.69,
                "avg_ram_private_mb": 1656.16,
                "max_ram_private_mb": 1667.84,
                "description": "LinearSVC with tuned parameters {'C': 1.55099139875943}",
            },
            "SGDClassifier": {
                "seed": 42,
                "accuracy": 0.9783,
                "precision": 0.97899,
                "recall": 0.96251,
                "f1": 0.97068,
                "time_s": 0.0418,
                "avg_cpu_percent": 75.6,
                "max_cpu_percent": 75.6,
                "avg_ram_mb": 185.19,
                "max_ram_mb": 185.19,
                "avg_ram_private_mb": 1633.67,
                "max_ram_private_mb": 1633.67,
                "description": (
                    "SGDClassifier with tuned parameters {'alpha': 0.0002549426318384641, 'loss':"
                    " 'hinge'}"
                ),
            },
            "VotingClassifier": {
                "seed": 42,
                "accuracy": 0.98002,
                "precision": 0.97834,
                "recall": 0.96787,
                "f1": 0.97308,
                "time_s": 3.5502,
                "avg_cpu_percent": 1487.7,
                "max_cpu_percent": 4007.1,
                "avg_ram_mb": 1539.86,
                "max_ram_mb": 1922.33,
                "avg_ram_private_mb": 3299.05,
                "max_ram_private_mb": 3613.34,
                "description": (
                    "VotingClassifier (soft voting) with members LogisticRegression +"
                    " RandomForestClassifier + LinearSVC with parameters: LogisticRegression: {'C':"
                    " 67.1581131106993, 'solver': 'liblinear'}, RandomForestClassifier:"
                    " {'n_estimators': 350, 'max_depth': 44, 'min_samples_split': 17}, LinearSVC:"
                    " {'C': 1.55099139875943}"
                ),
            },
            "auto_model": {
                "seed": 42,
                "accuracy": 0.97459,
                "precision": 0.95997,
                "recall": 0.97246,
                "f1": 0.96617,
                "time_s": 44.5322,
                "avg_cpu_percent": 1486.96,
                "max_cpu_percent": 2041.3,
                "avg_ram_mb": 5786.21,
                "max_ram_mb": 6639.47,
                "avg_ram_private_mb": 7481.44,
                "max_ram_private_mb": 8327.84,
                "description": (
                    "HistGradientBoostingClassifier with tuned parameters {'learning_rate':"
                    " 0.15301591494268837, 'max_iter': 156, 'max_depth': 7}."
                    " HistGradientBoostingClassifier enables non-linear decision boundary modeling"
                    " over engineered feature representations with histogram binning."
                ),
            },
        }

        # Load y_test
        if not os.path.exists(y_test_path):
            raise FileNotFoundError(f"Test labels file not found: {y_test_path}")
        y_test = np.ravel(np.load(y_test_path)).astype(int)

        # Check for seed_results.json
        seed_results_path = os.path.join(run_dir, "seed_results.json")
        seed_data = None
        if os.path.exists(seed_results_path):
            with open(seed_results_path, "r", encoding="utf-8") as f:
                seed_data = json.load(f)

        # Container for loaded evaluations
        model_results = {}
        roc_raw_data = {}

        for raw_name in trained_models:
            pred_file = os.path.join(run_dir, "predictions", f"{raw_name}_seed42.npz")
            if not os.path.exists(pred_file):
                raise FileNotFoundError(f"Prediction file for model {raw_name} not found at {pred_file}")

            npz = np.load(pred_file)
            if "pred" not in npz or "proba" not in npz:
                raise KeyError(f"Missing required keys ('pred', 'proba') in {pred_file}")

            pred = np.ravel(npz["pred"])
            proba = np.ravel(npz["proba"])

            if len(pred) != len(y_test):
                raise ValueError(
                    f"Prediction length mismatch for {raw_name}: expected {len(y_test)}, got {len(pred)}"
                )

            # Compute evaluation metrics
            acc = float(accuracy_score(y_test, pred))
            prec = float(precision_score(y_test, pred, zero_division=0))
            rec = float(recall_score(y_test, pred, zero_division=0))
            f1 = float(f1_score(y_test, pred, zero_division=0))

            fpr, tpr, _ = roc_curve(y_test, proba)
            calc_auc = float(roc_auc_score(y_test, proba))

            info = metrics_data.get(raw_name, {})
            desc = info.get("description", raw_name)
            formatted_name = format_detailed_model_name(raw_name, desc)

            # Store ROC curve data
            roc_raw_data[formatted_name] = {
                "fpr": fpr.tolist(),
                "tpr": tpr.tolist(),
                "auc": round(calc_auc, 5),
            }

            summary_entry = {
                "model_name": formatted_name,
                "accuracy": round(acc, 5),
                "precision": round(prec, 5),
                "recall": round(rec, 5),
                "f1_score": round(f1, 5),
                "auc": round(calc_auc, 5),
                "time_s": info.get("time_s", 0.0),
                "avg_cpu_percent": info.get("avg_cpu_percent", 0.0),
                "max_cpu_percent": info.get("max_cpu_percent", 0.0),
                "avg_ram_mb": info.get("avg_ram_mb", 0.0),
                "max_ram_mb": info.get("max_ram_mb", 0.0),
                "description": desc,
            }

            # Inject seed statistics if available
            if seed_data is not None:
                metrics_mean_std = seed_data.get("metrics_mean_std", {})
                if raw_name not in metrics_mean_std:
                    raise KeyError(f"Model {raw_name} missing from metrics_mean_std in seed_results.json")
                stats = metrics_mean_std[raw_name]
                summary_entry["accuracy_mean"] = stats["accuracy"][0]
                summary_entry["accuracy_std"] = stats["accuracy"][1]
                summary_entry["f1_mean"] = stats["f1"][0]
                summary_entry["f1_std"] = stats["f1"][1]
                summary_entry["precision_mean"] = stats["precision"][0]
                summary_entry["precision_std"] = stats["precision"][1]
                summary_entry["recall_mean"] = stats["recall"][0]
                summary_entry["recall_std"] = stats["recall"][1]

            model_results[formatted_name] = summary_entry

            # Store predictions for confusion matrices
            model_results[formatted_name]["_pred"] = pred
            model_results[formatted_name]["_raw_name"] = raw_name

        # Save ROC Raw Data JSON
        os.makedirs(os.path.dirname(roc_json_path), exist_ok=True)
        with open(roc_json_path, "w", encoding="utf-8") as f:
            json.dump(roc_raw_data, f, indent=2)

        # Save Metrics Summary JSON (without internal private arrays)
        clean_summary = {}
        for k, v in model_results.items():
            entry = {rk: rv for rk, rv in v.items() if not rk.startswith("_")}
            clean_summary[k] = entry

        with open(results_json_path, "w", encoding="utf-8") as f:
            json.dump(clean_summary, f, indent=2)

        # Plot 1: ROC Curves Plot
        plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
        fig, ax = plt.subplots(figsize=(10, 8), dpi=300)

        for formatted_name, rdata in roc_raw_data.items():
            ax.plot(
                rdata["fpr"],
                rdata["tpr"],
                lw=2,
                label=f"{formatted_name} (AUC = {rdata['auc']:.4f})",
            )

        ax.plot([0, 1], [0, 1], color="navy", lw=1.5, linestyle="--", label="Random Classifier")
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel("False Positive Rate", fontsize=12, fontweight="bold")
        ax.set_ylabel("True Positive Rate", fontsize=12, fontweight="bold")
        ax.set_title("Receiver Operating Characteristic (ROC) Curves", fontsize=14, fontweight="bold", pad=12)
        ax.legend(loc="lower right", fontsize=9, frameon=True)
        ax.grid(True, linestyle=":", alpha=0.6)
        plt.tight_layout()
        plt.savefig(roc_plot_path, dpi=300)
        plt.close()

        # Plot 2: Confusion Matrices
        num_models = len(trained_models)
        cols = 4
        rows = (num_models + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(18, rows * 4.2), dpi=300)
        axes_flat = axes.flatten()

        for idx, (formatted_name, data) in enumerate(model_results.items()):
            ax = axes_flat[idx]
            pred = data["_pred"]
            raw_name = data["_raw_name"]
            cm = confusion_matrix(y_test, pred)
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
                ax=ax,
                xticklabels=["Safe", "Phishing"],
                yticklabels=["Safe", "Phishing"],
                annot_kws={"size": 11, "weight": "bold"},
            )
            ax.grid(False)
            ax.set_title(formatted_name, fontsize=11, fontweight="bold", pad=8)
            ax.set_xlabel("Predicted Label", fontsize=10)
            ax.set_ylabel("True Label", fontsize=10)

            # Individual Confusion Matrix Plot
            fig_ind, ax_ind = plt.subplots(figsize=(6, 5), dpi=300)
            sns.heatmap(
                cm_norm,
                annot=annot_labels,
                fmt="",
                cmap="Blues",
                vmin=0.0,
                vmax=1.0,
                cbar=True,
                ax=ax_ind,
                xticklabels=["Safe", "Phishing"],
                yticklabels=["Safe", "Phishing"],
                annot_kws={"size": 12, "weight": "bold"},
            )
            ax_ind.grid(False)
            ax_ind.set_title(f"Confusion Matrix - {formatted_name}", fontsize=12, fontweight="bold", pad=10)
            ax_ind.set_xlabel("Predicted Label", fontsize=11, fontweight="bold")
            ax_ind.set_ylabel("True Label", fontsize=11, fontweight="bold")
            plt.tight_layout()

            clean_id = clean_filename_identifier(raw_name)
            ind_cm_path = os.path.join(os.path.dirname(cm_plot_path), f"confusion_matrix_{clean_id}.png")
            plt.savefig(ind_cm_path, dpi=300)
            plt.close(fig_ind)

        # Hide any extra subplot cells
        for idx in range(num_models, len(axes_flat)):
            fig.delaxes(axes_flat[idx])

        plt.tight_layout()
        plt.savefig(cm_plot_path, dpi=300)
        plt.close(fig)

        # Plot 3: Performance Metrics Comparison
        fig, ax = plt.subplots(figsize=(14, 7), dpi=300)
        models_list = list(model_results.keys())
        x = np.arange(len(models_list))
        width = 0.2

        accs = [model_results[m]["accuracy"] for m in models_list]
        precs = [model_results[m]["precision"] for m in models_list]
        recs = [model_results[m]["recall"] for m in models_list]
        f1s = [model_results[m]["f1_score"] for m in models_list]

        rects1 = ax.bar(x - 1.5 * width, accs, width, label="Accuracy", color="#1f77b4")
        rects2 = ax.bar(x - 0.5 * width, precs, width, label="Precision", color="#ff7f0e")
        rects3 = ax.bar(x + 0.5 * width, recs, width, label="Recall", color="#2ca02c")
        rects4 = ax.bar(x + 1.5 * width, f1s, width, label="F1-Score", color="#d62728")

        ax.set_ylabel("Score", fontsize=12, fontweight="bold")
        ax.set_title("Model Performance Comparison on Test Dataset", fontsize=14, fontweight="bold", pad=12)
        ax.set_xticks(x)
        ax.set_xticklabels(models_list, rotation=25, ha="right", fontsize=10, fontweight="bold")
        ax.set_ylim([0.85, 1.02])
        ax.legend(loc="lower right", fontsize=10, frameon=True)
        ax.grid(True, linestyle=":", alpha=0.6, axis="y")

        # Add bar labels
        for rects in [rects1, rects2, rects3, rects4]:
            for rect in rects:
                height = rect.get_height()
                ax.annotate(
                    f"{height:.3f}",
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    rotation=90,
                )

        plt.tight_layout()
        plt.savefig(performance_plot_path, dpi=300)
        plt.close()

        # Plot 4: Training Time Comparison
        fig, ax = plt.subplots(figsize=(12, 6), dpi=300)
        times = [model_results[m]["time_s"] for m in models_list]
        bars = ax.bar(models_list, times, color="#17becf", width=0.5, edgecolor="black", linewidth=0.8)

        ax.set_ylabel("Training Time (seconds)", fontsize=12, fontweight="bold")
        ax.set_title("Model Training Time Comparison", fontsize=14, fontweight="bold", pad=12)
        ax.set_xticklabels(models_list, rotation=25, ha="right", fontsize=10, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.6, axis="y")

        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.3f}s",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

        plt.tight_layout()
        plt.savefig(time_plot_path, dpi=300)
        plt.close()

        # Plot 5: Hardware Resource Consumption Comparison
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), dpi=300)
        x = np.arange(len(models_list))
        width = 0.35

        avg_cpu = [model_results[m]["avg_cpu_percent"] for m in models_list]
        max_cpu = [model_results[m]["max_cpu_percent"] for m in models_list]
        avg_ram = [model_results[m]["avg_ram_mb"] for m in models_list]
        max_ram = [model_results[m]["max_ram_mb"] for m in models_list]

        # CPU Subplot
        ax1.bar(x - width / 2, avg_cpu, width, label="Average CPU %", color="#4c72b0")
        ax1.bar(x + width / 2, max_cpu, width, label="Maximum CPU %", color="#c44e52")
        ax1.set_ylabel("CPU Usage (%)", fontsize=11, fontweight="bold")
        ax1.set_title("CPU Consumption Across Models", fontsize=13, fontweight="bold")
        ax1.set_xticks(x)
        ax1.set_xticklabels(models_list, rotation=30, ha="right", fontsize=9)
        ax1.legend(loc="upper left", fontsize=9)
        ax1.grid(True, linestyle=":", alpha=0.6, axis="y")

        # RAM Subplot
        ax2.bar(x - width / 2, avg_ram, width, label="Average RAM (MB)", color="#55a868")
        ax2.bar(x + width / 2, max_ram, width, label="Maximum RAM (MB)", color="#8172b2")
        ax2.set_ylabel("RAM Usage (MB)", fontsize=11, fontweight="bold")
        ax2.set_title("RAM Consumption Across Models", fontsize=13, fontweight="bold")
        ax2.set_xticks(x)
        ax2.set_xticklabels(models_list, rotation=30, ha="right", fontsize=9)
        ax2.legend(loc="upper left", fontsize=9)
        ax2.grid(True, linestyle=":", alpha=0.6, axis="y")

        plt.tight_layout()
        plt.savefig(resource_plot_path, dpi=300)
        plt.close()

        # Print JSON output to stdout
        output_summary = {
            "roc_plot_path": roc_plot_path,
            "cm_plot_path": cm_plot_path,
            "performance_plot_path": performance_plot_path,
            "time_plot_path": time_plot_path,
            "resource_plot_path": resource_plot_path,
            "results_json_path": results_json_path,
            "roc_json_path": roc_json_path,
        }

        print("<<<JSON_START>>>")
        print(json.dumps(output_summary, indent=2))
        print("<<<JSON_END>>>")

    except Exception as e:
        sys.stderr.write(f"Error during evaluation script execution: {str(e)}\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
