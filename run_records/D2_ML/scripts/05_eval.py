import os
import sys
import json
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_curve, roc_auc_score, confusion_matrix
)

def format_model_name(raw_name, description=""):
    """
    Dynamically format model names for composite/ensemble and auto models.
    """
    if raw_name == "VotingClassifier":
        return "VotingClassifier (LR + RF + SVC)"
    elif raw_name == "auto_model":
        if "HistGradientBoosting" in description:
            return "auto_model (HistGradientBoosting)"
        elif "CNN" in description or "BiGRU" in description:
            return "auto_model (CNN + BiGRU)"
        else:
            return "auto_model (HistGradientBoosting)"
    elif raw_name == "hybrid":
        return "HybridClassifier (ML + DL)"
    return raw_name

def sanitize_filename(name):
    """
    Sanitize model name to short alphanumeric string for filename safety.
    """
    clean = re.sub(r'\(.*?\)', '', name)
    clean = re.sub(r'[^a-zA-Z0-9_]', '_', clean)
    clean = re.sub(r'_+', '_', clean).strip('_')
    return clean if clean else "model"

def main():
    try:
        # ---------------------------------------------------------
        # Configuration & Input Data Setup
        # ---------------------------------------------------------
        pipeline_mode = "ML"
        trained_models = ["LogisticRegression","MultinomialNB","RandomForestClassifier","LinearSVC","SGDClassifier","VotingClassifier","GaussianNB","auto_model"]
        y_test_path = "C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D2_ML_2026-11-29_02-38-30/y_test.npy"
        models_dir = "C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D2_ML_2026-11-29_02-38-30/models"
        roc_json_path = "C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D2_ML_2026-11-29_02-38-30/roc_curve_data.json"
        results_json_path = "C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D2_ML_2026-11-29_02-38-30/auto_ML_results.json"
        
        roc_plot_path = "C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D2_ML_2026-11-29_02-38-30/roc_curve.png"
        cm_plot_path = "C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D2_ML_2026-11-29_02-38-30/confusion_matrix.png"
        performance_plot_path = "C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D2_ML_2026-11-29_02-38-30/model_performance_comparison.png"
        time_plot_path = "C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D2_ML_2026-11-29_02-38-30/model_training_time_comparison.png"
        resource_plot_path = "C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D2_ML_2026-11-29_02-38-30/model_resource_comparison.png"

        training_metrics = {"LogisticRegression":{"seed":42,"accuracy":0.98587,"precision":0.9851,"recall":0.98786,"f1":0.98648,"time_s":3.8627,"avg_cpu_percent":121.6,"max_cpu_percent":176.4,"avg_ram_mb":330.71,"max_ram_mb":332.42,"avg_ram_private_mb":1774.27,"max_ram_private_mb":1775.96,"description":"LogisticRegression with tuned parameters: {'C': 609.5837140370901, 'solver': 'liblinear'}."},"MultinomialNB":{"seed":42,"accuracy":0.96077,"precision":0.98781,"recall":0.9364,"f1":0.96142,"time_s":0.0198,"avg_cpu_percent":50.4,"max_cpu_percent":50.4,"avg_ram_mb":232.2,"max_ram_mb":232.2,"avg_ram_private_mb":1675.69,"max_ram_private_mb":1675.69,"description":"MultinomialNB with tuned parameters: {'alpha': 8.632008168602535e-05}."},"RandomForestClassifier":{"seed":42,"accuracy":0.98398,"precision":0.9789,"recall":0.99066,"f1":0.98475,"time_s":11.0642,"avg_cpu_percent":3004.99,"max_cpu_percent":4032.3,"avg_ram_mb":479.97,"max_ram_mb":557,"avg_ram_private_mb":1927.04,"max_ram_private_mb":2002.8,"description":"RandomForestClassifier with tuned parameters: {'n_estimators': 351, 'max_depth': 82, 'min_samples_split': 10}."},"LinearSVC":{"seed":42,"accuracy":0.98629,"precision":0.985,"recall":0.9888,"f1":0.9869,"time_s":0.8854,"avg_cpu_percent":121.06,"max_cpu_percent":173.6,"avg_ram_mb":335.45,"max_ram_mb":342.48,"avg_ram_private_mb":1781.21,"max_ram_private_mb":1788.24,"description":"LinearSVC with tuned parameters: {'C': 2.444474517718063}."},"SGDClassifier":{"seed":42,"accuracy":0.98514,"precision":0.98216,"recall":0.9895,"f1":0.98582,"time_s":0.1268,"avg_cpu_percent":91.6,"max_cpu_percent":126,"avg_ram_mb":247.61,"max_ram_mb":247.62,"avg_ram_private_mb":1691.14,"max_ram_private_mb":1691.14,"description":"SGDClassifier with tuned parameters: {'alpha': 5.9475783498842156e-05, 'loss': 'hinge'}."},"VotingClassifier":{"seed":42,"accuracy":0.988,"precision":0.9872,"recall":0.98985,"f1":0.98852,"time_s":14.0856,"avg_cpu_percent":2517.42,"max_cpu_percent":4032.3,"avg_ram_mb":2092.96,"max_ram_mb":2439.08,"avg_ram_private_mb":3760.04,"max_ram_private_mb":4077.67,"description":"VotingClassifier soft ensemble combining 3 base estimators: 1) LogisticRegression({'C': 609.5837140370901, 'solver': 'liblinear'}), 2) RandomForestClassifier({'n_estimators': 351, 'max_depth': 82, 'min_samples_split': 10}), and 3) CalibratedClassifierCV(LinearSVC({'C': 2.444474517718063}), method='sigmoid', cv=3)."},"GaussianNB":{"seed":42,"accuracy":0.96656,"precision":0.95913,"recall":0.97759,"f1":0.96827,"time_s":6.1614,"avg_cpu_percent":123.33,"max_cpu_percent":176.4,"avg_ram_mb":10513.28,"max_ram_mb":14282.71,"avg_ram_private_mb":13501.24,"max_ram_private_mb":16153.92,"description":"GaussianNB with tuned parameters: {'var_smoothing': 0.027381991013613997}."},"auto_model":{"seed":42,"accuracy":0.988,"precision":0.98393,"recall":0.99323,"f1":0.98856,"time_s":129.5973,"avg_cpu_percent":1544.73,"max_cpu_percent":2066.5,"avg_ram_mb":15039.31,"max_ram_mb":16105.54,"avg_ram_private_mb":16970.06,"max_ram_private_mb":17999.16,"description":"HistGradientBoostingClassifier with tuned parameters: {'learning_rate': 0.14762814393544113, 'max_iter': 230, 'max_depth': 12}. Gradient boosting on dense TF-IDF representations enables tree ensembles to split on continuous feature frequency boundaries, capturing non-linear interactions between key vocabulary terms that linear baselines may miss."}}

        run_dir = os.path.dirname(os.path.abspath(models_dir))
        
        # Load test labels
        if not os.path.exists(y_test_path):
            raise FileNotFoundError(f"Test labels file not found: {y_test_path}")
        y_test = np.ravel(np.load(y_test_path)).astype(int)

        # Check for multi-seed results file
        seed_results_path = os.path.join(run_dir, "seed_results.json")
        seed_data = None
        if os.path.exists(seed_results_path):
            with open(seed_results_path, "r", encoding="utf-8") as f:
                seed_data = json.load(f).get("metrics_mean_std", {})

        # Storage for evaluation results
        results_summary = {}
        roc_data = {}
        model_cms = {}
        
        # Process each model sequentially
        for raw_model_name in trained_models:
            pred_path = os.path.join(run_dir, "predictions", f"{raw_model_name}_seed42.npz")
            if not os.path.exists(pred_path):
                raise FileNotFoundError(f"Prediction file missing for model '{raw_model_name}': {pred_path}")
            
            data_npz = np.load(pred_path)
            if 'pred' not in data_npz or 'proba' not in data_npz:
                raise KeyError(f"Prediction file {pred_path} must contain 'pred' and 'proba' arrays.")
            
            pred = np.ravel(data_npz['pred'])
            proba = np.ravel(data_npz['proba'])
            
            if len(pred) != len(y_test):
                raise ValueError(f"Mismatch in length between predictions ({len(pred)}) and y_test ({len(y_test)}) for {raw_model_name}")

            # Compute evaluation metrics
            acc = float(accuracy_score(y_test, pred))
            prec = float(precision_score(y_test, pred, zero_division=0))
            rec = float(recall_score(y_test, pred, zero_division=0))
            f1 = float(f1_score(y_test, pred, zero_division=0))
            
            fpr, tpr, _ = roc_curve(y_test, proba)
            auc_val = float(roc_auc_score(y_test, proba))
            cm = confusion_matrix(y_test, pred)

            # Metadata and HW resources
            hw_info = training_metrics.get(raw_model_name, {})
            desc = hw_info.get("description", f"{raw_model_name} model.")
            fmt_name = format_model_name(raw_model_name, desc)
            
            model_entry = {
                "model_name": fmt_name,
                "accuracy": round(acc, 5),
                "precision": round(prec, 5),
                "recall": round(rec, 5),
                "f1_score": round(f1, 5),
                "auc": round(auc_val, 5),
                "time_s": hw_info.get("time_s", 0.0),
                "avg_cpu_percent": hw_info.get("avg_cpu_percent", 0.0),
                "max_cpu_percent": hw_info.get("max_cpu_percent", 0.0),
                "avg_ram_mb": hw_info.get("avg_ram_mb", 0.0),
                "max_ram_mb": hw_info.get("max_ram_mb", 0.0),
                "description": desc
            }

            if seed_data is not None:
                if raw_model_name not in seed_data:
                    raise KeyError(f"Model '{raw_model_name}' missing from seed_results.json metrics_mean_std")
                m_stats = seed_data[raw_model_name]
                model_entry.update({
                    "accuracy_mean": m_stats["accuracy"][0],
                    "accuracy_std": m_stats["accuracy"][1],
                    "f1_mean": m_stats["f1"][0],
                    "f1_std": m_stats["f1"][1],
                    "precision_mean": m_stats["precision"][0],
                    "precision_std": m_stats["precision"][1],
                    "recall_mean": m_stats["recall"][0],
                    "recall_std": m_stats["recall"][1]
                })

            results_summary[fmt_name] = model_entry
            roc_data[fmt_name] = {
                "fpr": fpr.tolist(),
                "tpr": tpr.tolist(),
                "auc": round(auc_val, 5)
            }
            model_cms[fmt_name] = (cm, raw_model_name)

        # ---------------------------------------------------------
        # Save JSON Outputs
        # ---------------------------------------------------------
        with open(results_json_path, "w", encoding="utf-8") as f:
            json.dump(results_summary, f, indent=2)
            
        with open(roc_json_path, "w", encoding="utf-8") as f:
            json.dump(roc_data, f, indent=2)

        # Set plot style globally
        sns.set_theme(style="whitegrid", palette="deep")
        plt.rcParams.update({"font.sans-serif": "Arial", "font.family": "sans-serif"})

        # ---------------------------------------------------------
        # 1. ROC Curves Plot
        # ---------------------------------------------------------
        plt.figure(figsize=(9, 7))
        for fmt_name, rdata in roc_data.items():
            plt.plot(rdata["fpr"], rdata["tpr"], lw=2, label=f"{fmt_name} (AUC = {rdata['auc']:.4f})")
        
        plt.plot([0, 1], [0, 1], color="gray", lw=1.5, linestyle="--", label="Random Classifier")
        plt.xlim([-0.01, 1.01])
        plt.ylim([-0.01, 1.01])
        plt.xlabel("False Positive Rate", fontsize=12, fontweight="bold")
        plt.ylabel("True Positive Rate", fontsize=12, fontweight="bold")
        plt.title("Receiver Operating Characteristic (ROC) Curves", fontsize=14, fontweight="bold", pad=12)
        plt.legend(loc="lower right", fontsize=9, frameon=True)
        plt.tight_layout()
        plt.savefig(roc_plot_path, dpi=300)
        plt.close()

        # ---------------------------------------------------------
        # 2. Confusion Matrices Plots (Combined & Individual)
        # ---------------------------------------------------------
        num_models = len(model_cms)
        cols = 4
        rows = int(np.ceil(num_models / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
        axes = np.array(axes).flatten()

        for idx, (fmt_name, (cm, raw_name)) in enumerate(model_cms.items()):
            ax = axes[idx]
            ax.grid(False)
            cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            
            annot_labels = np.array([
                [f"{cm[i, j]}\n({cm_norm[i, j]:.1%})" for j in range(2)]
                for i in range(2)
            ])
            
            sns.heatmap(
                cm_norm, annot=annot_labels, fmt="", cmap="Blues",
                vmin=0.0, vmax=1.0, cbar=False, ax=ax,
                xticklabels=["Safe", "Phishing"], yticklabels=["Safe", "Phishing"],
                annot_kws={"size": 10, "weight": "bold"}
            )
            ax.set_title(fmt_name, fontsize=11, fontweight="bold", pad=8)
            ax.set_xlabel("Predicted Label", fontsize=10)
            ax.set_ylabel("True Label", fontsize=10)

            # Individual Confusion Matrix Plot
            fig_ind, ax_ind = plt.subplots(figsize=(5, 4))
            ax_ind.grid(False)
            sns.heatmap(
                cm_norm, annot=annot_labels, fmt="", cmap="Blues",
                vmin=0.0, vmax=1.0, cbar=True, ax=ax_ind,
                xticklabels=["Safe", "Phishing"], yticklabels=["Safe", "Phishing"],
                annot_kws={"size": 11, "weight": "bold"}
            )
            ax_ind.set_title(f"Confusion Matrix: {fmt_name}", fontsize=12, fontweight="bold", pad=10)
            ax_ind.set_xlabel("Predicted Label", fontsize=11)
            ax_ind.set_ylabel("True Label", fontsize=11)
            fig_ind.tight_layout()
            
            clean_name = sanitize_filename(raw_name)
            ind_path = os.path.join(os.path.dirname(cm_plot_path), f"confusion_matrix_{clean_name}.png")
            fig_ind.savefig(ind_path, dpi=300)
            plt.close(fig_ind)

        # Hide unused subplots in combined grid
        for idx in range(num_models, len(axes)):
            axes[idx].axis('off')

        fig.suptitle("Confusion Matrix Comparison Across Models", fontsize=16, fontweight="bold", y=1.02)
        fig.tight_layout()
        fig.savefig(cm_plot_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

        # ---------------------------------------------------------
        # 3. Model Performance Comparison (Grouped Bar Chart)
        # ---------------------------------------------------------
        model_names_list = list(results_summary.keys())
        acc_list = [results_summary[m]["accuracy"] for m in model_names_list]
        prec_list = [results_summary[m]["precision"] for m in model_names_list]
        rec_list = [results_summary[m]["recall"] for m in model_names_list]
        f1_list = [results_summary[m]["f1_score"] for m in model_names_list]

        x = np.arange(len(model_names_list))
        width = 0.2

        fig, ax = plt.subplots(figsize=(12, 6))
        ax.bar(x - 1.5 * width, acc_list, width, label='Accuracy', color='#2b5c8f')
        ax.bar(x - 0.5 * width, prec_list, width, label='Precision', color='#4682b4')
        ax.bar(x + 0.5 * width, rec_list, width, label='Recall', color='#6baed6')
        ax.bar(x + 1.5 * width, f1_list, width, label='F1-Score', color='#9ecae1')

        ax.set_ylabel('Score', fontsize=12, fontweight='bold')
        ax.set_title('Model Performance Comparison (Metrics)', fontsize=14, fontweight='bold', pad=12)
        ax.set_xticks(x)
        ax.set_xticklabels(model_names_list, rotation=25, ha='right', fontsize=10)
        ax.set_ylim([0.85, 1.02])
        ax.legend(loc='lower right', fontsize=10)
        ax.grid(True, linestyle='--', alpha=0.5)

        fig.tight_layout()
        fig.savefig(performance_plot_path, dpi=300)
        plt.close(fig)

        # ---------------------------------------------------------
        # 4. Model Training Time Comparison Plot
        # ---------------------------------------------------------
        times_list = [results_summary[m]["time_s"] for m in model_names_list]

        fig, ax = plt.subplots(figsize=(10, 5))
        bars = ax.bar(model_names_list, times_list, color='#3182bd', width=0.5)
        ax.set_ylabel('Training Time (seconds)', fontsize=12, fontweight='bold')
        ax.set_title('Model Training Time Comparison', fontsize=14, fontweight='bold', pad=12)
        ax.set_xticklabels(model_names_list, rotation=25, ha='right', fontsize=10)
        ax.grid(True, linestyle='--', alpha=0.5)

        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.2f}s',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=9, fontweight='bold')

        fig.tight_layout()
        fig.savefig(time_plot_path, dpi=300)
        plt.close(fig)

        # ---------------------------------------------------------
        # 5. Hardware Resource Consumption Comparison Plot
        # ---------------------------------------------------------
        avg_cpu = [results_summary[m]["avg_cpu_percent"] for m in model_names_list]
        max_cpu = [results_summary[m]["max_cpu_percent"] for m in model_names_list]
        avg_ram = [results_summary[m]["avg_ram_mb"] for m in model_names_list]
        max_ram = [results_summary[m]["max_ram_mb"] for m in model_names_list]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        # CPU Subplot
        ax1.bar(x - width/2, avg_cpu, width, label='Avg CPU %', color='#e6550d')
        ax1.bar(x + width/2, max_cpu, width, label='Max CPU %', color='#fdae6b')
        ax1.set_ylabel('CPU Usage (%)', fontsize=12, fontweight='bold')
        ax1.set_title('CPU Resource Utilization', fontsize=13, fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels(model_names_list, rotation=30, ha='right', fontsize=9)
        ax1.legend(loc='upper left', fontsize=10)
        ax1.grid(True, linestyle='--', alpha=0.5)

        # RAM Subplot
        ax2.bar(x - width/2, avg_ram, width, label='Avg RAM (MB)', color='#31a354')
        ax2.bar(x + width/2, max_ram, width, label='Max RAM (MB)', color='#a1d99b')
        ax2.set_ylabel('RAM Consumption (MB)', fontsize=12, fontweight='bold')
        ax2.set_title('RAM Resource Utilization', fontsize=13, fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels(model_names_list, rotation=30, ha='right', fontsize=9)
        ax2.legend(loc='upper left', fontsize=10)
        ax2.grid(True, linestyle='--', alpha=0.5)

        fig.suptitle('Hardware Resource Consumption Comparison', fontsize=15, fontweight='bold', y=0.98)
        fig.tight_layout()
        fig.savefig(resource_plot_path, dpi=300)
        plt.close(fig)

        # ---------------------------------------------------------
        # Final JSON Output Print to stdout
        # ---------------------------------------------------------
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
        sys.stderr.write(f"Execution Error: {str(e)}\n")
        sys.exit(1)

if __name__ == "__main__":
    main()
