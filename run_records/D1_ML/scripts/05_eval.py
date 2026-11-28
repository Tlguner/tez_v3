import os
import sys
import json
import math
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc, roc_auc_score, confusion_matrix

def main():
    # Setup paths
    y_test_path = r"C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_00-59-52/y_test.npy"
    models_dir = r"C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_00-59-52/models"
    run_dir = os.path.dirname(os.path.abspath(models_dir))
    predictions_dir = os.path.join(run_dir, "predictions")

    roc_plot_path = os.path.join(run_dir, "roc_curve.png")
    cm_plot_path = os.path.join(run_dir, "confusion_matrix.png")
    resource_plot_path = r"C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_00-59-52/model_resource_comparison.png"
    results_json_path = os.path.join(run_dir, "auto_ML_results.json")
    roc_json_path = os.path.join(run_dir, "roc_curve_data.json")

    plots_dir = r"C:/TU/deu/tez_v3/thesis_pipeline/plots"
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(os.path.dirname(resource_plot_path), exist_ok=True)

    performance_plot_path = os.path.join(plots_dir, "model_performance_comparison.png")
    time_plot_path = os.path.join(plots_dir, "model_training_time_comparison.png")

    trained_models = [
        "LogisticRegression", "MultinomialNB", "GaussianNB", 
        "RandomForestClassifier", "LinearSVC", "SGDClassifier", 
        "VotingClassifier", "auto_model"
    ]

    training_metrics = {
        "LogisticRegression":{"accuracy":0.9803,"precision":0.9798,"recall":0.9671,"f1":0.9734,"time_s":0.6517,"avg_cpu_percent":78.92,"max_cpu_percent":107.8,"avg_ram_mb":202.59,"max_ram_mb":211.56,"description":"LogisticRegression with tuned parameters: {'C': 9.534205873339024, 'solver': 'liblinear'}"},
        "MultinomialNB":{"accuracy":0.9703,"precision":0.9732,"recall":0.9464,"f1":0.9597,"time_s":0.0154,"avg_cpu_percent":0,"max_cpu_percent":0,"avg_ram_mb":176.81,"max_ram_mb":176.81,"description":"MultinomialNB with tuned parameters: {'alpha': 0.03148911647956861}"},
        "GaussianNB":{"accuracy":0.9409,"precision":0.9086,"recall":0.9357,"f1":0.922,"time_s":1.7568,"avg_cpu_percent":89.18,"max_cpu_percent":108,"avg_ram_mb":2020.91,"max_ram_mb":2833.58,"description":"GaussianNB with tuned parameters: {'var_smoothing': 8.310291962997715e-09}"},
        "RandomForestClassifier":{"accuracy":0.964,"precision":0.9639,"recall":0.9388,"f1":0.9512,"time_s":1.629,"avg_cpu_percent":2133,"max_cpu_percent":3071.1,"avg_ram_mb":224.84,"max_ram_mb":243.92,"description":"RandomForestClassifier with tuned parameters: {'n_estimators': 178, 'max_depth': 30, 'min_samples_split': 5}"},
        "LinearSVC":{"accuracy":0.9806,"precision":0.9784,"recall":0.9694,"f1":0.9739,"time_s":0.4237,"avg_cpu_percent":71.93,"max_cpu_percent":108,"avg_ram_mb":202.22,"max_ram_mb":214.46,"description":"LinearSVC with tuned parameters: {'C': 1.9661361279521166}"},
        "SGDClassifier":{"accuracy":0.9766,"precision":0.9789,"recall":0.9579,"f1":0.9683,"time_s":0.0811,"avg_cpu_percent":0,"max_cpu_percent":0,"avg_ram_mb":179.55,"max_ram_mb":179.55,"description":"SGDClassifier with tuned parameters: {'alpha': 0.0003725393839578887, 'loss': 'hinge'}"},
        "VotingClassifier":{"accuracy":0.9806,"precision":0.9799,"recall":0.9679,"f1":0.9738,"time_s":6.7534,"avg_cpu_percent":4.83,"max_cpu_percent":38.5,"avg_ram_mb":180.15,"max_ram_mb":193.18,"description":"Soft VotingClassifier ensemble of LogisticRegression + RandomForestClassifier + LinearSVC. Members: LogisticRegression({'C': 9.534205873339024, 'solver': 'liblinear'}), RandomForestClassifier({'n_estimators': 178, 'max_depth': 30, 'min_samples_split': 5}), CalibratedClassifierCV(LinearSVC({'C': 1.9661361279521166}), method='sigmoid', cv=3)."},
        "auto_model":{"accuracy":0.966,"precision":0.9493,"recall":0.9602,"f1":0.9547,"time_s":48.9364,"avg_cpu_percent":1334.68,"max_cpu_percent":1738,"avg_ram_mb":2949.18,"max_ram_mb":3881.92,"description":"HistGradientBoostingClassifier (auto_model) with parameters: {'learning_rate': 0.09919746168921204, 'max_iter': 104, 'max_depth': 8}. HistGradientBoostingClassifier provides non-linear tree-based gradient boosting capability. When applied to dense representations derived from high-dimensional TF-IDF features, it effectively captures complex interactions between terms."}
    }

    # Load test labels
    if not os.path.exists(y_test_path):
        raise FileNotFoundError(f"Test labels file not found: {y_test_path}")
    y_test = np.ravel(np.load(y_test_path)).astype(int)

    # Check for seed_results.json
    seed_results_path = os.path.join(run_dir, "seed_results.json")
    seed_data = {}
    if os.path.exists(seed_results_path):
        with open(seed_results_path, 'r', encoding='utf-8') as f:
            seed_data = json.load(f)

    # Formatter for display model names
    def get_formatted_name(model_name):
        if model_name == "VotingClassifier":
            return "VotingClassifier (LR + RF + SVC)"
        elif model_name == "auto_model":
            return "auto_model (HistGradientBoosting)"
        return model_name

    metrics_summary_json = {}
    roc_curve_json = {}

    model_eval_results = {}
    roc_data_store = {}

    for raw_name in trained_models:
        formatted_name = get_formatted_name(raw_name)
        pred_file = os.path.join(predictions_dir, f"{raw_name}_seed42.npz")
        
        if not os.path.exists(pred_file):
            raise FileNotFoundError(f"Prediction file missing for model {raw_name}: {pred_file}")
        
        data = np.load(pred_file)
        pred = data["pred"]
        proba = data["proba"]

        if len(pred) != len(y_test):
            raise ValueError(f"Mismatch in size: pred({len(pred)}) vs y_test({len(y_test)}) for model {raw_name}")

        acc = float(accuracy_score(y_test, pred))
        prec = float(precision_score(y_test, pred, zero_division=0))
        rec = float(recall_score(y_test, pred, zero_division=0))
        f1 = float(f1_score(y_test, pred, zero_division=0))

        fpr, tpr, _ = roc_curve(y_test, proba)
        roc_auc_val = float(roc_auc_score(y_test, proba))

        cm = confusion_matrix(y_test, pred)

        t_data = training_metrics.get(raw_name, {})
        
        model_entry = {
            "model_name": formatted_name,
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "f1": round(f1, 4),
            "auc": round(roc_auc_val, 4),
            "time_s": t_data.get("time_s", 0.0),
            "avg_cpu_percent": t_data.get("avg_cpu_percent", 0.0),
            "max_cpu_percent": t_data.get("max_cpu_percent", 0.0),
            "avg_ram_mb": t_data.get("avg_ram_mb", 0.0),
            "max_ram_mb": t_data.get("max_ram_mb", 0.0),
            "description": t_data.get("description", "")
        }

        if raw_name in seed_data:
            model_entry["accuracy_mean"] = seed_data[raw_name].get("accuracy_mean")
            model_entry["accuracy_std"] = seed_data[raw_name].get("accuracy_std")
            model_entry["f1_mean"] = seed_data[raw_name].get("f1_mean")
            model_entry["f1_std"] = seed_data[raw_name].get("f1_std")
        elif formatted_name in seed_data:
            model_entry["accuracy_mean"] = seed_data[formatted_name].get("accuracy_mean")
            model_entry["accuracy_std"] = seed_data[formatted_name].get("accuracy_std")
            model_entry["f1_mean"] = seed_data[formatted_name].get("f1_mean")
            model_entry["f1_std"] = seed_data[formatted_name].get("f1_std")

        metrics_summary_json[formatted_name] = model_entry
        roc_curve_json[formatted_name] = {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "auc": round(roc_auc_val, 4)
        }

        model_eval_results[formatted_name] = {
            "raw_name": raw_name,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "auc": roc_auc_val,
            "time_s": t_data.get("time_s", 0.0),
            "avg_cpu": t_data.get("avg_cpu_percent", 0.0),
            "max_cpu": t_data.get("max_cpu_percent", 0.0),
            "avg_ram": t_data.get("avg_ram_mb", 0.0),
            "max_ram": t_data.get("max_ram_mb", 0.0),
            "cm": cm
        }
        roc_data_store[formatted_name] = (fpr, tpr, roc_auc_val)

    # Save JSON files
    with open(results_json_path, 'w', encoding='utf-8') as f:
        json.dump(metrics_summary_json, f, indent=4)

    with open(roc_json_path, 'w', encoding='utf-8') as f:
        json.dump(roc_curve_json, f, indent=4)

    # Set publication styling
    sns.set_theme(style="whitegrid", palette="muted")
    plt.rcParams.update({'font.sans-serif': 'DejaVu Sans', 'font.family': 'sans-serif'})

    # 1. ROC Curves Plot
    plt.figure(figsize=(9, 7))
    for name, (fpr, tpr, auc_val) in roc_data_store.items():
        plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc_val:.4f})")
    plt.plot([0, 1], [0, 1], color='grey', lw=1.5, linestyle='--', label='Random Chance')
    plt.xlim([-0.01, 1.01])
    plt.ylim([-0.01, 1.01])
    plt.xlabel('False Positive Rate (FPR)', fontsize=12, fontweight='bold')
    plt.ylabel('True Positive Rate (TPR)', fontsize=12, fontweight='bold')
    plt.title('Receiver Operating Characteristic (ROC) Curves', fontsize=14, fontweight='bold', pad=15)
    plt.legend(loc="lower right", fontsize=9, frameon=True)
    plt.tight_layout()
    plt.savefig(roc_plot_path, dpi=300)
    plt.close()

    # 2. Confusion Matrices
    num_models = len(trained_models)
    cols = 4
    rows = math.ceil(num_models / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(16, 4 * rows))
    axes = axes.flatten()

    for idx, (fmt_name, res) in enumerate(model_eval_results.items()):
        ax = axes[idx]
        ax.grid(False)
        cm = res["cm"]
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        annot_labels = np.array([
            [f"{cm[i, j]}\n({cm_normalized[i, j]:.1%})" for j in range(2)] 
            for i in range(2)
        ])

        sns.heatmap(
            cm_normalized, annot=annot_labels, fmt="", cmap="Blues", cbar=True,
            vmin=0.0, vmax=1.0, ax=ax, xticklabels=["Safe", "Phishing"], yticklabels=["Safe", "Phishing"],
            annot_kws={"size": 10, "weight": "bold"}
        )
        ax.set_title(fmt_name, fontsize=11, fontweight='bold', pad=10)
        ax.set_xlabel('Predicted Label', fontsize=10)
        ax.set_ylabel('True Label', fontsize=10)

    for idx in range(num_models, len(axes)):
        fig.delaxes(axes[idx])

    plt.suptitle('Comparative Confusion Matrices', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(cm_plot_path, dpi=300, bbox_inches='tight')
    plt.close()

    # Individual Confusion Matrix Plots
    for fmt_name, res in model_eval_results.items():
        raw_name = res["raw_name"]
        clean_name = re.sub(r'[^a-zA-Z0-9_]', '', raw_name)
        ind_cm_path = os.path.join(os.path.dirname(cm_plot_path), f"confusion_matrix_{clean_name}.png")

        fig, ax = plt.subplots(figsize=(6, 5))
        ax.grid(False)
        cm = res["cm"]
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        annot_labels = np.array([
            [f"{cm[i, j]}\n({cm_normalized[i, j]:.1%})" for j in range(2)] 
            for i in range(2)
        ])

        sns.heatmap(
            cm_normalized, annot=annot_labels, fmt="", cmap="Blues", cbar=True,
            vmin=0.0, vmax=1.0, ax=ax, xticklabels=["Safe", "Phishing"], yticklabels=["Safe", "Phishing"],
            annot_kws={"size": 12, "weight": "bold"}
        )
        ax.set_title(f"Confusion Matrix - {fmt_name}", fontsize=12, fontweight='bold', pad=12)
        ax.set_xlabel('Predicted Label', fontsize=11)
        ax.set_ylabel('True Label', fontsize=11)
        plt.tight_layout()
        plt.savefig(ind_cm_path, dpi=300)
        plt.close()

    # 3. Model Performance Comparison Chart
    model_names = list(model_eval_results.keys())
    accuracies = [model_eval_results[m]["accuracy"] for m in model_names]
    precisions = [model_eval_results[m]["precision"] for m in model_names]
    recalls = [model_eval_results[m]["recall"] for m in model_names]
    f1s = [model_eval_results[m]["f1"] for m in model_names]

    x = np.arange(len(model_names))
    width = 0.2

    fig, ax = plt.subplots(figsize=(14, 7))
    ax.bar(x - 1.5*width, accuracies, width, label='Accuracy', color='#2b5c8f')
    ax.bar(x - 0.5*width, precisions, width, label='Precision', color='#4695d6')
    ax.bar(x + 0.5*width, recalls, width, label='Recall', color='#70b8e8')
    ax.bar(x + 1.5*width, f1s, width, label='F1-Score', color='#1d3557')

    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=25, ha='right', fontsize=10, fontweight='bold')
    ax.set_ylim([0.85, 1.02])
    ax.legend(loc='lower right', fontsize=11)
    ax.grid(axis='y', linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.savefig(performance_plot_path, dpi=300)
    plt.close()

    # 4. Training Time Comparison Chart
    times = [model_eval_results[m]["time_s"] for m in model_names]

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(model_names, times, color='#e76f51', width=0.55)
    ax.set_ylabel('Training Time (seconds)', fontsize=12, fontweight='bold')
    ax.set_title('Model Training Time Comparison', fontsize=14, fontweight='bold', pad=15)
    ax.set_xticklabels(model_names, rotation=25, ha='right', fontsize=10, fontweight='bold')
    ax.grid(axis='y', linestyle='--', alpha=0.7)

    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.2f}s',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),  
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9, fontweight='bold')

    plt.tight_layout()
    plt.savefig(time_plot_path, dpi=300)
    plt.close()

    # 5. Hardware Resource Consumption Subplots
    avg_cpu = [model_eval_results[m]["avg_cpu"] for m in model_names]
    max_cpu = [model_eval_results[m]["max_cpu"] for m in model_names]
    avg_ram = [model_eval_results[m]["avg_ram"] for m in model_names]
    max_ram = [model_eval_results[m]["max_ram"] for m in model_names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    w = 0.35
    ax1.bar(x - w/2, avg_cpu, w, label='Average CPU %', color='#2a9d8f')
    ax1.bar(x + w/2, max_cpu, w, label='Maximum CPU %', color='#e76f51')
    ax1.set_ylabel('CPU Usage (%)', fontsize=12, fontweight='bold')
    ax1.set_title('CPU Consumption Comparison', fontsize=13, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(model_names, rotation=25, ha='right', fontsize=9, fontweight='bold')
    ax1.legend(loc='upper left', fontsize=10)
    ax1.grid(axis='y', linestyle='--', alpha=0.7)

    ax2.bar(x - w/2, avg_ram, w, label='Average RAM (MB)', color='#457b9d')
    ax2.bar(x + w/2, max_ram, w, label='Maximum RAM (MB)', color='#1d3557')
    ax2.set_ylabel('RAM Usage (MB)', fontsize=12, fontweight='bold')
    ax2.set_title('RAM Consumption Comparison', fontsize=13, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(model_names, rotation=25, ha='right', fontsize=9, fontweight='bold')
    ax2.legend(loc='upper left', fontsize=10)
    ax2.grid(axis='y', linestyle='--', alpha=0.7)

    plt.suptitle('Hardware Resource Consumption Comparison', fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(resource_plot_path, dpi=300, bbox_inches='tight')
    plt.close()

    # Print output JSON block
    output_info = {
        "roc_plot_path": roc_plot_path,
        "cm_plot_path": cm_plot_path,
        "performance_plot_path": performance_plot_path,
        "time_plot_path": time_plot_path,
        "resource_plot_path": resource_plot_path,
        "results_json_path": results_json_path,
        "roc_json_path": roc_json_path
    }

    print("<<<JSON_START>>>")
    print(json.dumps(output_info, indent=2))
    print("<<<JSON_END>>>")

if __name__ == "__main__":
    main()
