import os
import sys
import json
import re
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    roc_auc_score,
    confusion_matrix
)

def sanitize_model_name(name: str) -> str:
    """Strips parenthetical details, spaces, and special characters to produce a short clean identifier."""
    clean = re.sub(r'\(.*?\)', '', name)
    clean = re.sub(r'[^a-zA-Z0-9_]', '', clean.strip())
    return clean

def format_display_name(raw_name: str, description: str = "") -> str:
    """Formats raw model names into detailed academic display names including underlying sub-models."""
    if raw_name == "VotingClassifier":
        return "VotingClassifier (LR + RF + SVC)"
    elif raw_name == "auto_model":
        return "auto_model (HistGradientBoosting)"
    elif raw_name == "hybrid":
        return "ML-Hybrid Ensemble (LR + RF + SVC)"
    return raw_name

def main():
    try:
        pipeline_mode = "ML"
        trained_models_raw = [
            "LogisticRegression",
            "MultinomialNB",
            "GaussianNB",
            "RandomForestClassifier",
            "LinearSVC",
            "SGDClassifier",
            "VotingClassifier",
            "auto_model"
        ]

        test_labels_path = "C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D2_ML_2026-11-29_02-38-30/y_test.npy"
        models_dir = "C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D2_ML_2026-11-29_02-38-30/models"
        roc_json_path = "C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D2_ML_2026-11-29_02-38-30/roc_curve_data.json"
        results_json_path = "C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D2_ML_2026-11-29_02-38-30/auto_ML_results.json"
        
        roc_plot_path = "C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D2_ML_2026-11-29_02-38-30/roc_curve.png"
        cm_plot_path = "C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D2_ML_2026-11-29_02-38-30/confusion_matrix.png"
        performance_plot_path = "C:/TU/deu/tez_v3/thesis_pipeline/plots/model_performance_comparison.png"
        time_plot_path = "C:/TU/deu/tez_v3/thesis_pipeline/plots/model_training_time_comparison.png"
        resource_plot_path = "C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D2_ML_2026-11-29_02-38-30/model_resource_comparison.png"

        training_metrics = {
            "LogisticRegression": {"accuracy": 0.9859, "precision": 0.9851, "recall": 0.9879, "f1": 0.9865, "avg_cpu_percent": 136.37, "max_cpu_percent": 200.3, "avg_ram_mb": 331.93, "max_ram_mb": 332.92, "time_s": 8.9591, "description": "L2 Logistic Regression with parameters {'C': 609.5837140370901, 'solver': 'liblinear'}"},
            "MultinomialNB": {"accuracy": 0.9608, "precision": 0.9878, "recall": 0.9364, "f1": 0.9614, "avg_cpu_percent": 60.1, "max_cpu_percent": 100.2, "avg_ram_mb": 233.87, "max_ram_mb": 234.38, "time_s": 0.0812, "description": "Multinomial Naive Bayes with smoothing alpha {'alpha': 8.632008168602535e-05}"},
            "GaussianNB": {"accuracy": 0.9666, "precision": 0.9591, "recall": 0.9776, "f1": 0.9683, "avg_cpu_percent": 138.72, "max_cpu_percent": 184.8, "avg_ram_mb": 8748.66, "max_ram_mb": 11531.46, "time_s": 15.3539, "description": "Gaussian Naive Bayes with variance smoothing {'var_smoothing': 0.027381991013613997}"},
            "RandomForestClassifier": {"accuracy": 0.984, "precision": 0.9789, "recall": 0.9907, "f1": 0.9847, "avg_cpu_percent": 2699.4, "max_cpu_percent": 3659.0, "avg_ram_mb": 487.07, "max_ram_mb": 561.7, "time_s": 45.263, "description": "Random Forest Classifier with parameters {'n_estimators': 351, 'max_depth': 82, 'min_samples_split': 10}"},
            "LinearSVC": {"accuracy": 0.9863, "precision": 0.985, "recall": 0.9888, "f1": 0.9869, "avg_cpu_percent": 130.08, "max_cpu_percent": 200.3, "avg_ram_mb": 335.6, "max_ram_mb": 339.09, "time_s": 2.2755, "description": "Linear Support Vector Classifier with parameters {'C': 2.444474517718063}"},
            "SGDClassifier": {"accuracy": 0.9851, "precision": 0.9822, "recall": 0.9895, "f1": 0.9858, "avg_cpu_percent": 128.15, "max_cpu_percent": 140.2, "avg_ram_mb": 244.65, "max_ram_mb": 244.66, "time_s": 0.2799, "description": "Stochastic Gradient Descent Classifier with parameters {'alpha': 5.9475783498842156e-05, 'loss': 'hinge'}"},
            "VotingClassifier": {"accuracy": 0.988, "precision": 0.9872, "recall": 0.9898, "f1": 0.9885, "avg_cpu_percent": 2321.55, "max_cpu_percent": 3211.0, "avg_ram_mb": 2094.79, "max_ram_mb": 2446.95, "time_s": 95.3153, "description": "LogisticRegression + RandomForestClassifier + LinearSVC: Soft voting hybrid ensemble combining LogisticRegression ({'C': 609.5837140370901, 'solver': 'liblinear'}), RandomForestClassifier ({'n_estimators': 351, 'max_depth': 82, 'min_samples_split': 10}), and CalibratedClassifierCV(LinearSVC({'C': 2.444474517718063}), method='sigmoid', cv=3)"},
            "auto_model": {"accuracy": 0.988, "precision": 0.9839, "recall": 0.9932, "f1": 0.9886, "avg_cpu_percent": 1508.37, "max_cpu_percent": 2066.5, "avg_ram_mb": 13424.62, "max_ram_mb": 15264.19, "time_s": 355.0364, "description": "HistGradientBoostingClassifier with parameters {'learning_rate': 0.14762814393544113, 'max_iter': 230, 'max_depth': 12}. Histogram-based gradient boosting converts sparse features to dense sub-matrices locally to effectively capture non-linear interactions and feature dependencies in high-dimensional text data."}
        }

        # 1. Load Test Labels
        if not os.path.exists(test_labels_path):
            raise FileNotFoundError(f"Test labels file not found: {test_labels_path}")
        y_test = np.ravel(np.load(test_labels_path)).astype(int)

        run_dir = os.path.dirname(os.path.abspath(models_dir))
        predictions_dir = os.path.join(run_dir, "predictions")

        # 2. Check Seed Results JSON
        seed_results_path = os.path.join(run_dir, "seed_results.json")
        seed_data = None
        if os.path.exists(seed_results_path):
            with open(seed_results_path, "r", encoding="utf-8") as f:
                seed_data = json.load(f)

        results_summary = {}
        roc_data = {}
        confusion_matrices = {}

        # 3. Process each trained model
        for raw_model_name in trained_models_raw:
            pred_path = os.path.join(predictions_dir, f"{raw_model_name}_seed42.npz")
            if not os.path.exists(pred_path):
                raise FileNotFoundError(f"Prediction file missing for model '{raw_model_name}': {pred_path}")
            
            data = np.load(pred_path)
            pred = data["pred"]
            proba = data["proba"]

            if len(pred) != len(y_test):
                raise ValueError(f"Length mismatch for model '{raw_model_name}': pred len {len(pred)} != y_test len {len(y_test)}")

            # Metrics evaluation
            acc = float(accuracy_score(y_test, pred))
            prec = float(precision_score(y_test, pred, pos_label=1, zero_division=0))
            rec = float(recall_score(y_test, pred, pos_label=1, zero_division=0))
            f1 = float(f1_score(y_test, pred, pos_label=1, zero_division=0))
            
            fpr, tpr, _ = roc_curve(y_test, proba)
            auc_val = float(roc_auc_score(y_test, proba))

            # Hardware and training metrics lookup
            meta = training_metrics.get(raw_model_name, {})
            desc = meta.get("description", "")
            display_name = format_display_name(raw_model_name, desc)

            # Confusion Matrix calculation
            cm = confusion_matrix(y_test, pred)
            confusion_matrices[display_name] = (cm, raw_model_name)

            # Build Metrics Summary JSON entry
            model_entry = {
                "model_name": display_name,
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "f1_score": f1,
                "auc": auc_val,
                "time_s": float(meta.get("time_s", 0.0)),
                "avg_cpu_percent": float(meta.get("avg_cpu_percent", 0.0)),
                "max_cpu_percent": float(meta.get("max_cpu_percent", 0.0)),
                "avg_ram_mb": float(meta.get("avg_ram_mb", 0.0)),
                "max_ram_mb": float(meta.get("max_ram_mb", 0.0)),
                "description": desc
            }

            if seed_data is not None:
                metrics_std = seed_data.get("metrics_mean_std", {})
                if raw_model_name not in metrics_std:
                    raise KeyError(f"Model '{raw_model_name}' missing from seed_results.json metrics_mean_std.")
                
                m_dict = metrics_std[raw_model_name]
                model_entry["accuracy_mean"] = float(m_dict["accuracy"][0])
                model_entry["accuracy_std"] = float(m_dict["accuracy"][1])
                model_entry["f1_mean"] = float(m_dict["f1"][0])
                model_entry["f1_std"] = float(m_dict["f1"][1])
                model_entry["precision_mean"] = float(m_dict["precision"][0])
                model_entry["precision_std"] = float(m_dict["precision"][1])
                model_entry["recall_mean"] = float(m_dict["recall"][0])
                model_entry["recall_std"] = float(m_dict["recall"][1])

            results_summary[display_name] = model_entry

            # ROC Data JSON entry
            roc_data[display_name] = {
                "fpr": [float(x) for x in fpr],
                "tpr": [float(x) for x in tpr],
                "auc": auc_val
            }

        # 4. Save JSON Files
        os.makedirs(os.path.dirname(results_json_path), exist_ok=True)
        with open(results_json_path, "w", encoding="utf-8") as f:
            json.dump(results_summary, f, indent=2)

        os.makedirs(os.path.dirname(roc_json_path), exist_ok=True)
        with open(roc_json_path, "w", encoding="utf-8") as f:
            json.dump(roc_data, f, indent=2)

        # Matplotlib global style settings for academic publications
        sns.set_theme(style="whitegrid", font="sans-serif")
        palette = sns.color_palette("deep")

        # 5. Plot ROC Curves
        plt.figure(figsize=(9, 7))
        for idx, (d_name, r_info) in enumerate(roc_data.items()):
            plt.plot(
                r_info["fpr"], 
                r_info["tpr"], 
                lw=2, 
                label=f"{d_name} (AUC = {r_info['auc']:.4f})"
            )
        plt.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1.5, label="Random Classifier")
        plt.xlim([-0.01, 1.01])
        plt.ylim([-0.01, 1.01])
        plt.xlabel("False Positive Rate", fontsize=12, fontweight='bold')
        plt.ylabel("True Positive Rate", fontsize=12, fontweight='bold')
        plt.title("Receiver Operating Characteristic (ROC) Curves", fontsize=14, fontweight='bold', pad=12)
        plt.legend(loc="lower right", fontsize=9, frameon=True)
        plt.tight_layout()
        os.makedirs(os.path.dirname(roc_plot_path), exist_ok=True)
        plt.savefig(roc_plot_path, dpi=300)
        plt.close()

        # 6. Confusion Matrices
        # A) Grid Composite Figure
        n_models = len(trained_models_raw)
        cols = 4
        rows = (n_models + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.5 * rows))
        axes = axes.flatten()

        class_labels = ["Safe", "Phishing"]

        for idx, (d_name, (cm, raw_name)) in enumerate(confusion_matrices.items()):
            ax = axes[idx]
            ax.grid(False)
            cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            annot_labels = np.array([
                [f"{cm[i, j]}\n({cm_norm[i, j]:.1%})" for j in range(2)] 
                for i in range(2)
            ])
            
            sns.heatmap(
                cm_norm, 
                annot=annot_labels, 
                fmt="", 
                cmap="Blues", 
                vmin=0.0, 
                vmax=1.0, 
                cbar=(idx % cols == cols - 1),
                xticklabels=class_labels, 
                yticklabels=class_labels,
                ax=ax
            )
            ax.set_title(d_name, fontsize=11, fontweight='bold')
            ax.set_xlabel("Predicted Label", fontsize=10)
            ax.set_ylabel("True Label", fontsize=10)

        # Hide any unused subplots
        for idx in range(n_models, len(axes)):
            fig.delaxes(axes[idx])

        plt.suptitle("Confusion Matrix Comparison Across Models", fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        os.makedirs(os.path.dirname(cm_plot_path), exist_ok=True)
        plt.savefig(cm_plot_path, dpi=300, bbox_inches="tight")
        plt.close()

        # B) Individual Confusion Matrix Figures
        for d_name, (cm, raw_name) in confusion_matrices.items():
            clean_name = sanitize_model_name(raw_name)
            indiv_cm_path = os.path.join(os.path.dirname(cm_plot_path), f"confusion_matrix_{clean_name}.png")
            
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.grid(False)
            cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            annot_labels = np.array([
                [f"{cm[i, j]}\n({cm_norm[i, j]:.1%})" for j in range(2)] 
                for i in range(2)
            ])
            
            sns.heatmap(
                cm_norm, 
                annot=annot_labels, 
                fmt="", 
                cmap="Blues", 
                vmin=0.0, 
                vmax=1.0, 
                xticklabels=class_labels, 
                yticklabels=class_labels,
                ax=ax
            )
            ax.set_title(f"Confusion Matrix: {d_name}", fontsize=12, fontweight='bold')
            ax.set_xlabel("Predicted Label", fontsize=11, fontweight='bold')
            ax.set_ylabel("True Label", fontsize=11, fontweight='bold')
            plt.tight_layout()
            plt.savefig(indiv_cm_path, dpi=300)
            plt.close()

        # 7. Model Performance Metrics Comparison (Grouped Bar Chart)
        model_names = list(results_summary.keys())
        acc_list = [results_summary[m]["accuracy"] for m in model_names]
        prec_list = [results_summary[m]["precision"] for m in model_names]
        rec_list = [results_summary[m]["recall"] for m in model_names]
        f1_list = [results_summary[m]["f1_score"] for m in model_names]

        x = np.arange(len(model_names))
        width = 0.2

        plt.figure(figsize=(14, 7))
        plt.bar(x - 1.5 * width, acc_list, width, label='Accuracy', color=palette[0])
        plt.bar(x - 0.5 * width, prec_list, width, label='Precision', color=palette[1])
        plt.bar(x + 0.5 * width, rec_list, width, label='Recall', color=palette[2])
        plt.bar(x + 1.5 * width, f1_list, width, label='F1-Score', color=palette[3])

        plt.xlabel("Models", fontsize=12, fontweight='bold')
        plt.ylabel("Score", fontsize=12, fontweight='bold')
        plt.title("Model Performance Metrics Comparison", fontsize=14, fontweight='bold', pad=12)
        plt.xticks(x, model_names, rotation=25, ha="right", fontsize=10)
        plt.ylim([0.85, 1.01])
        plt.legend(loc="lower right", fontsize=10, frameon=True)
        plt.tight_layout()
        os.makedirs(os.path.dirname(performance_plot_path), exist_ok=True)
        plt.savefig(performance_plot_path, dpi=300)
        plt.close()

        # 8. Training Time Comparison Plot
        times_list = [results_summary[m]["time_s"] for m in model_names]

        plt.figure(figsize=(12, 6))
        bars = plt.bar(model_names, times_list, color=palette[4], width=0.5)
        plt.xlabel("Models", fontsize=12, fontweight='bold')
        plt.ylabel("Training Time (seconds)", fontsize=12, fontweight='bold')
        plt.title("Model Training Time Comparison", fontsize=14, fontweight='bold', pad=12)
        plt.xticks(rotation=25, ha="right", fontsize=10)
        
        for bar in bars:
            yval = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2.0, yval + (max(times_list) * 0.01), f"{yval:.2f}s", ha='center', va='bottom', fontsize=9)
            
        plt.tight_layout()
        os.makedirs(os.path.dirname(time_plot_path), exist_ok=True)
        plt.savefig(time_plot_path, dpi=300)
        plt.close()

        # 9. Hardware Resource Consumption Plot (Dual Subplot)
        avg_cpu = [results_summary[m]["avg_cpu_percent"] for m in model_names]
        max_cpu = [results_summary[m]["max_cpu_percent"] for m in model_names]
        avg_ram = [results_summary[m]["avg_ram_mb"] for m in model_names]
        max_ram = [results_summary[m]["max_ram_mb"] for m in model_names]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

        # Subplot 1: CPU Utilization
        x_cpu = np.arange(len(model_names))
        w_res = 0.35
        ax1.bar(x_cpu - w_res / 2, avg_cpu, w_res, label='Average CPU %', color=palette[0])
        ax1.bar(x_cpu + w_res / 2, max_cpu, w_res, label='Maximum CPU %', color=palette[1])
        ax1.set_xlabel("Models", fontsize=11, fontweight='bold')
        ax1.set_ylabel("CPU Utilization (%)", fontsize=11, fontweight='bold')
        ax1.set_title("CPU Consumption Comparison", fontsize=13, fontweight='bold')
        ax1.set_xticks(x_cpu)
        ax1.set_xticklabels(model_names, rotation=25, ha="right", fontsize=9)
        ax1.legend(loc="upper left", fontsize=9)

        # Subplot 2: RAM Utilization
        ax2.bar(x_cpu - w_res / 2, avg_ram, w_res, label='Average RAM (MB)', color=palette[2])
        ax2.bar(x_cpu + w_res / 2, max_ram, w_res, label='Maximum RAM (MB)', color=palette[3])
        ax2.set_xlabel("Models", fontsize=11, fontweight='bold')
        ax2.set_ylabel("RAM Memory (MB)", fontsize=11, fontweight='bold')
        ax2.set_title("RAM Consumption Comparison", fontsize=13, fontweight='bold')
        ax2.set_xticks(x_cpu)
        ax2.set_xticklabels(model_names, rotation=25, ha="right", fontsize=9)
        ax2.legend(loc="upper left", fontsize=9)

        plt.suptitle("Hardware Resource Consumption Analysis", fontsize=15, fontweight='bold', y=1.02)
        plt.tight_layout()
        os.makedirs(os.path.dirname(resource_plot_path), exist_ok=True)
        plt.savefig(resource_plot_path, dpi=300, bbox_inches="tight")
        plt.close()

        # 10. Output JSON result block to stdout
        output_payload = {
            "roc_plot_path": roc_plot_path,
            "cm_plot_path": cm_plot_path,
            "performance_plot_path": performance_plot_path,
            "time_plot_path": time_plot_path,
            "resource_plot_path": resource_plot_path,
            "results_json_path": results_json_path,
            "roc_json_path": roc_json_path
        }

        print("<<<JSON_START>>>")
        print(json.dumps(output_payload, indent=2))
        print("<<<JSON_END>>>")

    except Exception as e:
        sys.stderr.write(f"Error executing evaluation script: {str(e)}\n")
        sys.exit(1)

if __name__ == "__main__":
    main()
