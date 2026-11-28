import os
import re
import sys
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, roc_auc_score, confusion_matrix

# Set global academic plot styles
plt.rcParams.update({
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.titlesize': 13
})

def format_model_name(raw_name):
    """Dynamically format composite and AI-designed model names to include sub-components."""
    if raw_name == "VotingClassifier":
        return "VotingClassifier (LR + RF + SVC)"
    elif raw_name == "auto_model":
        return "auto_model (HistGradientBoosting)"
    elif raw_name == "hybrid":
        return "Hybrid (Ensemble)"
    return raw_name

def sanitize_filename(raw_name):
    """Sanitize model names for safe file naming without parentheticals or invalid path characters."""
    clean = re.sub(r'[^a-zA-Z0-9_]', '', raw_name)
    return clean if clean else "model"

def main():
    try:
        # Paths configuration
        pipeline_mode = "ML"
        trained_models = [
            "LogisticRegression", "MultinomialNB", "GaussianNB", 
            "RandomForestClassifier", "LinearSVC", "SGDClassifier", 
            "VotingClassifier", "auto_model"
        ]
        
        y_test_path = r"C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_18-42-28/y_test.npy"
        models_dir = r"C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_18-42-28/models"
        run_dir = os.path.dirname(os.path.abspath(models_dir))
        
        results_json_path = r"C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_18-42-28/auto_ML_results.json"
        roc_json_path = r"C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_18-42-28/roc_curve_data.json"
        roc_plot_path = r"C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_18-42-28/roc_curve.png"
        cm_plot_path = r"C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_18-42-28/confusion_matrix.png"
        performance_plot_path = r"C:/TU/deu/tez_v3/thesis_pipeline/plots/model_performance_comparison.png"
        time_plot_path = r"C:/TU/deu/tez_v3/thesis_pipeline/plots/model_training_time_comparison.png"
        resource_plot_path = r"C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_18-42-28/model_resource_comparison.png"

        # Provided training metrics and descriptions
        training_metrics = {
            "LogisticRegression": {"seed":42,"accuracy":0.9806,"precision":0.9791,"recall":0.9686,"f1":0.9738,"time_s":0.904,"avg_cpu_percent":137.01,"max_cpu_percent":160.3,"avg_ram_mb":208.43,"max_ram_mb":211.35,"description":"LogisticRegression with parameters: C=67.1581131106993, solver=liblinear."},
            "MultinomialNB": {"seed":42,"accuracy":0.9703,"precision":0.974,"recall":0.9457,"f1":0.9596,"time_s":0.0166,"avg_cpu_percent":74.4,"max_cpu_percent":74.4,"avg_ram_mb":176.76,"max_ram_mb":176.76,"description":"MultinomialNB with parameters: alpha=0.02795971782466298."},
            "GaussianNB": {"seed":42,"accuracy":0.9612,"precision":0.9296,"recall":0.9694,"f1":0.9491,"time_s":2.1366,"avg_cpu_percent":129.16,"max_cpu_percent":180.3,"avg_ram_mb":2055.2,"max_ram_mb":2833.52,"description":"GaussianNB with parameters: var_smoothing=0.0016915253121838163."},
            "RandomForestClassifier": {"seed":42,"accuracy":0.9675,"precision":0.9635,"recall":0.9487,"f1":0.9561,"time_s":4.3038,"avg_cpu_percent":2413.42,"max_cpu_percent":3525.6,"avg_ram_mb":240.33,"max_ram_mb":262.4,"description":"RandomForestClassifier with parameters: n_estimators=350, max_depth=44, min_samples_split=17."},
            "LinearSVC": {"seed":42,"accuracy":0.9797,"precision":0.9776,"recall":0.9679,"f1":0.9727,"time_s":0.4936,"avg_cpu_percent":132.47,"max_cpu_percent":198.4,"avg_ram_mb":214.37,"max_ram_mb":219.38,"description":"LinearSVC with parameters: C=1.55099139875943."},
            "SGDClassifier": {"seed":42,"accuracy":0.9783,"precision":0.979,"recall":0.9625,"f1":0.9707,"time_s":0.0966,"avg_cpu_percent":50.05,"max_cpu_percent":80.1,"avg_ram_mb":184.6,"max_ram_mb":184.6,"description":"SGDClassifier with parameters: alpha=0.0002549426318384641, loss=hinge."},
            "VotingClassifier": {"seed":42,"accuracy":0.98,"precision":0.9783,"recall":0.9679,"f1":0.9731,"time_s":9.6578,"avg_cpu_percent":1385.5,"max_cpu_percent":3425.5,"avg_ram_mb":1549.05,"max_ram_mb":1936.81,"description":"VotingClassifier soft voting ensemble over members LogisticRegression + RandomForestClassifier + LinearSVC: LogisticRegression(C=67.1581131106993, solver=liblinear), RandomForestClassifier(n_estimators=350, max_depth=44, min_samples_split=17), and CalibratedClassifierCV(LinearSVC(C=1.55099139875943), method='sigmoid', cv=3)."},
            "auto_model": {"seed":42,"accuracy":0.9746,"precision":0.96,"recall":0.9725,"f1":0.9662,"time_s":92.8535,"avg_cpu_percent":1429.18,"max_cpu_percent":1963.1,"avg_ram_mb":5765.49,"max_ram_mb":6614.3,"description":"HistGradientBoostingClassifier architecture with parameters: learning_rate=0.15301591494268837, max_iter=156, max_depth=7. Histogram-based binning partitions features efficiently into discrete intervals, allowing fast non-linear decision boundary modeling and strong feature-interaction capture across high-dimensional TF-IDF vectors."}
        }

        # Ensure output directories exist
        for p in [results_json_path, roc_json_path, roc_plot_path, cm_plot_path, performance_plot_path, time_plot_path, resource_plot_path]:
            os.makedirs(os.path.dirname(p), exist_ok=True)

        # Load ground truth labels
        if not os.path.exists(y_test_path):
            raise FileNotFoundError(f"Test labels file not found at {y_test_path}")
        y_test = np.ravel(np.load(y_test_path)).astype(int)

        # Load seed_results.json if present
        seed_results_path = os.path.join(run_dir, "seed_results.json")
        seed_metrics_map = {}
        if os.path.exists(seed_results_path):
            with open(seed_results_path, "r", encoding="utf-8") as f:
                seed_data = json.load(f)
                seed_metrics_map = seed_data.get("metrics_mean_std", {})

        eval_results = {}
        roc_data = {}
        predictions_dict = {}

        for raw_name in trained_models:
            pred_file = os.path.join(run_dir, "predictions", f"{raw_name}_seed42.npz")
            if not os.path.exists(pred_file):
                raise FileNotFoundError(f"Prediction file for model '{raw_name}' not found at: {pred_file}")

            data = np.load(pred_file)
            pred = np.ravel(data["pred"]).astype(int)
            proba = np.ravel(data["proba"]).astype(float)

            if len(pred) != len(y_test):
                raise ValueError(f"Mismatch in prediction length ({len(pred)}) and y_test length ({len(y_test)}) for model {raw_name}")

            display_name = format_model_name(raw_name)

            # Metrics calculation
            acc = float(accuracy_score(y_test, pred))
            prec = float(precision_score(y_test, pred, pos_label=1, zero_division=0))
            rec = float(recall_score(y_test, pred, pos_label=1, zero_division=0))
            f1_val = float(f1_score(y_test, pred, pos_label=1, zero_division=0))

            fpr, tpr, _ = roc_curve(y_test, proba)
            auc_val = float(roc_auc_score(y_test, proba))

            meta = training_metrics.get(raw_name, {})
            model_summary = {
                "model_name": display_name,
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1_score": round(f1_val, 4),
                "auc": round(auc_val, 4),
                "time_s": meta.get("time_s", 0.0),
                "avg_cpu_percent": meta.get("avg_cpu_percent", 0.0),
                "max_cpu_percent": meta.get("max_cpu_percent", 0.0),
                "avg_ram_mb": meta.get("avg_ram_mb", 0.0),
                "max_ram_mb": meta.get("max_ram_mb", 0.0),
                "description": meta.get("description", "")
            }

            if seed_metrics_map:
                if raw_name not in seed_metrics_map:
                    raise KeyError(f"Model '{raw_name}' missing from seed_results.json metrics_mean_std")
                m_std = seed_metrics_map[raw_name]
                model_summary.update({
                    "accuracy_mean": float(m_std["accuracy"][0]),
                    "accuracy_std": float(m_std["accuracy"][1]),
                    "f1_mean": float(m_std["f1"][0]),
                    "f1_std": float(m_std["f1"][1]),
                    "precision_mean": float(m_std["precision"][0]),
                    "precision_std": float(m_std["precision"][1]),
                    "recall_mean": float(m_std["recall"][0]),
                    "recall_std": float(m_std["recall"][1])
                })

            eval_results[display_name] = model_summary
            roc_data[display_name] = {
                "fpr": fpr.tolist(),
                "tpr": tpr.tolist(),
                "auc": round(auc_val, 4)
            }
            predictions_dict[display_name] = {
                "pred": pred,
                "raw_name": raw_name
            }

        # Save Metrics Summary JSON
        with open(results_json_path, "w", encoding="utf-8") as f:
            json.dump(eval_results, f, indent=2)

        # Save ROC Curve Raw Data JSON
        with open(roc_json_path, "w", encoding="utf-8") as f:
            json.dump(roc_data, f, indent=2)

        # 1. ROC Curves Plot
        plt.figure(figsize=(8, 6))
        for display_name, rdata in roc_data.items():
            plt.plot(rdata["fpr"], rdata["tpr"], label=f"{display_name} (AUC = {rdata['auc']:.4f})", linewidth=1.5)
        plt.plot([0, 1], [0, 1], 'k--', label='Random Chance', linewidth=1)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curves')
        plt.legend(loc="lower right")
        plt.grid(True, linestyle=':', alpha=0.6)
        plt.tight_layout()
        plt.savefig(roc_plot_path, dpi=300)
        plt.close()

        # 2. Confusion Matrix Plots
        num_models = len(trained_models)
        cols = 4
        rows = int(np.ceil(num_models / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.5 * rows))
        axes = np.array(axes).reshape(-1)

        for idx, (display_name, info) in enumerate(predictions_dict.items()):
            ax = axes[idx]
            cm = confusion_matrix(y_test, info["pred"])
            cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            annot_labels = np.array([
                [f"{cm[i, j]}\n({cm_norm[i, j]:.1%})" for j in range(2)]
                for i in range(2)
            ])
            sns.heatmap(
                cm_norm, annot=annot_labels, fmt="", cmap="Blues",
                vmin=0.0, vmax=1.0, ax=ax, cbar=False,
                xticklabels=["Safe", "Phishing"], yticklabels=["Safe", "Phishing"]
            )
            ax.grid(False)
            ax.set_title(display_name, fontsize=10)
            ax.set_xlabel("Predicted Label")
            ax.set_ylabel("True Label")

            # Save individual confusion matrix plot
            clean_name = sanitize_filename(info["raw_name"])
            indiv_cm_path = os.path.join(os.path.dirname(cm_plot_path), f"confusion_matrix_{clean_name}.png")
            fig_indiv, ax_indiv = plt.subplots(figsize=(4.5, 3.8))
            sns.heatmap(
                cm_norm, annot=annot_labels, fmt="", cmap="Blues",
                vmin=0.0, vmax=1.0, ax=ax_indiv, cbar=True,
                xticklabels=["Safe", "Phishing"], yticklabels=["Safe", "Phishing"]
            )
            ax_indiv.grid(False)
            ax_indiv.set_title(f"Confusion Matrix - {display_name}")
            ax_indiv.set_xlabel("Predicted Label")
            ax_indiv.set_ylabel("True Label")
            plt.tight_layout()
            plt.savefig(indiv_cm_path, dpi=300)
            plt.close(fig_indiv)

        for idx in range(num_models, len(axes)):
            fig.delaxes(axes[idx])

        fig.tight_layout()
        fig.savefig(cm_plot_path, dpi=300)
        plt.close(fig)

        # 3. Model Performance Comparison Plot
        labels = list(eval_results.keys())
        accuracy_vals = [eval_results[m]["accuracy"] for m in labels]
        f1_vals = [eval_results[m]["f1_score"] for m in labels]
        precision_vals = [eval_results[m]["precision"] for m in labels]
        recall_vals = [eval_results[m]["recall"] for m in labels]

        x = np.arange(len(labels))
        width = 0.2

        plt.figure(figsize=(12, 6))
        plt.bar(x - 1.5 * width, accuracy_vals, width, label='Accuracy', color='#1f77b4')
        plt.bar(x - 0.5 * width, f1_vals, width, label='F1-Score', color='#2ca02c')
        plt.bar(x + 0.5 * width, precision_vals, width, label='Precision', color='#ff7f0e')
        plt.bar(x + 1.5 * width, recall_vals, width, label='Recall', color='#d62728')

        plt.ylabel('Score')
        plt.title('Model Performance Metrics Comparison')
        plt.xticks(x, labels, rotation=25, ha='right')
        plt.ylim([0.85, 1.02])
        plt.legend(loc='lower right')
        plt.grid(True, axis='y', linestyle=':', alpha=0.6)
        plt.tight_layout()
        plt.savefig(performance_plot_path, dpi=300)
        plt.close()

        # 4. Model Training Time Comparison Plot
        time_vals = [eval_results[m]["time_s"] for m in labels]

        plt.figure(figsize=(10, 5))
        bars = plt.bar(labels, time_vals, color='#3498db', width=0.5)
        plt.ylabel('Training Time (seconds)')
        plt.title('Model Training Time Comparison')
        plt.xticks(rotation=25, ha='right')
        plt.grid(True, axis='y', linestyle=':', alpha=0.6)
        
        for bar in bars:
            yval = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2.0, yval, f"{yval:.2f}s", ha='center', va='bottom', fontsize=8)

        plt.tight_layout()
        plt.savefig(time_plot_path, dpi=300)
        plt.close()

        # 5. Hardware Resource Consumption Comparison Plot
        avg_cpu = [eval_results[m]["avg_cpu_percent"] for m in labels]
        max_cpu = [eval_results[m]["max_cpu_percent"] for m in labels]
        avg_ram = [eval_results[m]["avg_ram_mb"] for m in labels]
        max_ram = [eval_results[m]["max_ram_mb"] for m in labels]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        w = 0.35
        ax1.bar(x - w/2, avg_cpu, w, label='Avg CPU %', color='#34495e')
        ax1.bar(x + w/2, max_cpu, w, label='Max CPU %', color='#e74c3c')
        ax1.set_ylabel('CPU Usage (%)')
        ax1.set_title('CPU Resource Utilization')
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, rotation=25, ha='right')
        ax1.legend()
        ax1.grid(True, axis='y', linestyle=':', alpha=0.6)

        ax2.bar(x - w/2, avg_ram, w, label='Avg RAM (MB)', color='#2980b9')
        ax2.bar(x + w/2, max_ram, w, label='Max RAM (MB)', color='#8e44ad')
        ax2.set_ylabel('RAM Usage (MB)')
        ax2.set_title('RAM Resource Utilization')
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, rotation=25, ha='right')
        ax2.legend()
        ax2.grid(True, axis='y', linestyle=':', alpha=0.6)

        plt.tight_layout()
        plt.savefig(resource_plot_path, dpi=300)
        plt.close()

        # Print JSON output summary block strictly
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

    except Exception as e:
        sys.stderr.write(f"Error executing evaluation script: {str(e)}\n")
        sys.exit(1)

if __name__ == "__main__":
    main()
