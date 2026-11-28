Write a Python script that uses the training results of the models and the test dataset information to plot the ROC curve, Confusion Matrix, hardware resource consumption, and F1/Accuracy/Precision/Recall comparison graphs.

- Pipeline Mode: "${mode}"
- Trained Models: ${models_trained}
- Test Features Path (not needed): "${test_features_path}"
- Test Labels Path: "${test_labels_path}"
- Models Directory: "${models_dir}"
- ROC Data JSON Path: "${roc_json_path}"
- Models Training Metrics: ${models_metrics}
- Resource Plot Path: "${resource_plot_path}"

INPUTS (the training step already saved everything; NOTHING is re-predicted and NO model file is loaded):
- Test labels: `y_test = np.ravel(np.load("${test_labels_path}")).astype(int)`.
- Let `run_dir = os.path.dirname(os.path.abspath("${models_dir}"))`. The seed-42 test predictions of every trained model are in `run_dir/predictions/<model_name>_seed42.npz`, with the arrays `pred` (0/1 labels) and `proba` (positive-class score; for LinearSVC and SGDClassifier it is the decision-function margin, which is fine for ROC but is NOT a probability). `<model_name>` is exactly an entry of the Trained Models list.
- Load them with `np.load(path)`; check that `len(pred) == len(y_test)` and RAISE an error otherwise. If a file is missing, RAISE an error. Do NOT generate mock predictions, do NOT fall back to anything else, do NOT load `.pkl`, `.h5` or `.pt` model files and do NOT import `auto_DL_models`.
- Compute accuracy, precision, recall, F1 (binary, positive class = phishing = 1) from `pred`, and ROC / AUC with `roc_curve(y_test, proba)` and `roc_auc_score(y_test, proba)`. The test features file is not needed.
- If `run_dir/seed_results.json` exists, read it. Its structure is `{"seeds": [...], "models": {...}, "metrics_mean_std": {"<model_name>": {"accuracy": [mean, std], "f1": [mean, std], ...}}}`. For every model add to that model's entry in the Metrics Summary JSON the keys `accuracy_mean`, `accuracy_std`, `f1_mean`, `f1_std`, `precision_mean`, `precision_std`, `recall_mean`, `recall_std` taken from `metrics_mean_std[<raw model_name>]` (mean and population standard deviation over the five seeds exactly as stored; do not recompute them; the lookup key is the raw model name used for the prediction file, not the display name). If a model is missing in that file, RAISE an error; if the file itself is missing, omit these keys.
- Run sequentially; do NOT use `multiprocessing` or `threading`.
- ERROR HANDLING: if anything fails, raise the exception or exit with a non-zero code so that the self-healing mechanism can detect and fix the issue.


GRAPHICAL AND JSON REQUIREMENTS:
- IMPORTANT: All text, titles, labels, legends, axis markings, and ticks in the generated plots MUST be written in English (suitable for international academic journals).
- For composite/ensemble models (like `VotingClassifier`, `hybrid`) and AI-designed models (like `auto_model`), dynamically format their names in the plots and JSON outputs (under both keys and `model_name` fields) to include their underlying sub-models or layers in parentheses (e.g., `VotingClassifier (LR + RF + SVC)` or `auto_model (CNN + BiGRU)`).

TASKS:
1. For each model (including ML-Hybrid Ensemble and ML-AutoModel), calculate ROC (tpr, fpr) values on the test dataset.
2. Save the outputs into two separate JSON files:
   - **Metrics Summary JSON** ("${results_json_path}"): A clean, lightweight JSON that saves only the general performance metrics of the models (`model_name`, `accuracy`, `precision`, `recall`, `f1_score`, `auc`, `time_s`, `avg_cpu_percent`, `max_cpu_percent`, `avg_ram_mb`, `max_ram_mb`, and `description` containing the structural descriptions of the models). The `model_name` used as keys or values in this JSON must be the formatted detailed names (like `VotingClassifier (LR + RF + SVC)` or `auto_model (CNN + BiGRU)`), and the `description` field must explicitly state their underlying architectures/constituent classifiers. This file MUST NOT contain the large `fpr` and `tpr` lists! Read the models' `time_s` and hardware utilization data from `${models_metrics}`.
   - **ROC Curve Raw Data JSON** ("${roc_json_path}"): A JSON that associates and saves the large `fpr` and `tpr` float lists with model names, which are needed to plot the ROC curve. The model name keys in this JSON must also use the formatted detailed names.
3. Plotting Graphs:
   - Save the ROC curves of all models in a single plot as "${roc_plot_path}".
    - Confusion Matrix Plots:
      - Plot a single large comparative graph containing subplots of the Confusion Matrices for all models (including the best-performing model) and save it to the "${cm_plot_path}" path.
      - In addition, plot individual Confusion Matrix graphs for each model and save them as separate files. 
         **CRITICAL FILENAME SANITIZATION RULE**: To prevent Windows MAX_PATH (260-character) path length limits or invalid filename character errors, the model name used in the individual confusion matrix filename MUST be sanitized. Strip out any parenthetical details, layer specifications, spaces, parentheses, arrows, brackets, and keep ONLY a short alphanumeric identifier (e.g., use `confusion_matrix_auto_model.png`, `confusion_matrix_TextCNN.png`, or `confusion_matrix_HybridCNN.png`). Save them as f"{os.path.dirname(cm_plot_path)}/confusion_matrix_{clean_model_name}.png".
      - **CRITICAL CONFUSION MATRIX STYLING RULES (Academic Standard)**:
        1. **Turn off Gridlines**: You MUST call `ax.grid(False)` or `plt.grid(False)` on each confusion matrix subplot/figure. Failing to do this creates an ugly "grid-inside-grid" effect over the matrix cells.
        2. **Normalization & Color Bar Consistency**: Always plot the heatmap using the **normalized** confusion matrix (percentages between `0.0` and `1.0` calculated row-wise: `cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]`). Set `vmin=0.0` and `vmax=1.0` on the heatmap. This ensures that the colorbar scale is always between 0% and 100% (0.0 to 1.0) and looks identical across all models, rather than showing raw counts stretching to 2000.
        3. **Cell Annotations (Prevent Overlaps)**: Display **both** the raw count and the percentage inside each cell, formatted as: `f"{count}\n({pct:.1%})"` (e.g., `1850\n(98.5%)` or `35\n(1.5%)`).
           - **CRITICAL**: To prevent text overlaps, DO NOT pass `annot=True` to `sns.heatmap` and DO NOT write manual loops (like nested `for` loops with `ax.text` or `plt.text`) to draw numbers. Instead, create a 2D list of formatted strings:
             `annot_labels = np.array([[f"{cm[i, j]}\n({cm_normalized[i, j]:.1%})" for j in range(2)] for i in range(2)])`
             And pass it directly as the `annot` parameter: `sns.heatmap(cm_normalized, annot=annot_labels, fmt="", ...)`
        4. **Labels**: Use clear class labels on the axes: `["Safe", "Phishing"]`.
   - Plot a grouped bar chart comparing Accuracy, F1-Score, Precision, and Recall values of all models side-by-side and save it as "${performance_plot_path}".
   - Plot a bar chart comparing models' training times (`time_s`) in seconds and save it as "${time_plot_path}" (read time data from `${models_metrics}`).
   - Plot a dual-subplot bar chart comparing models' CPU and RAM resource consumptions and save it as "${resource_plot_path}" (read hardware usage data from `${models_metrics}`). The left subplot must compare CPU (Average and Maximum %), and the right subplot must compare RAM (Average and Maximum MB).
4. Print only the following to stdout:
<<<JSON_START>>>
{
  "roc_plot_path": "${roc_plot_path}",
  "cm_plot_path": "${cm_plot_path}",
  "performance_plot_path": "${performance_plot_path}",
  "time_plot_path": "${time_plot_path}",
  "resource_plot_path": "${resource_plot_path}",
  "results_json_path": "${results_json_path}",
  "roc_json_path": "${roc_json_path}"
}
<<<JSON_END>>>
Do not print anything else.
