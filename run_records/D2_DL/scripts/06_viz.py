# -*- coding: utf-8 -*-
import os
import json
import time
import warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse
import joblib
from sklearn.calibration import calibration_curve
from sklearn.manifold import TSNE
from sklearn.decomposition import TruncatedSVD
import sys
import io

# Force UTF-8 encoding
if hasattr(sys.stdout, 'buffer'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
if hasattr(sys.stderr, 'buffer'):
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

warnings.filterwarnings("ignore")

# Parameters (filled dynamically by client.js)
MODE = "DL"
MODELS_DIR = "C:/TU/deu/tez_v3/thesis_pipeline/DL/runs/run_D2_DL_2026-11-30_13-19-15/models"
TEST_FEATURES_PATH = "C:/TU/deu/tez_v3/thesis_pipeline/DL/runs/run_D2_DL_2026-11-30_13-19-15/X_test.npy"
TEST_LABELS_PATH = "C:/TU/deu/tez_v3/thesis_pipeline/DL/runs/run_D2_DL_2026-11-30_13-19-15/y_test.npy"
CLEANED_DATASET_PATH = "C:/TU/deu/tez_v3/thesis_pipeline/DL/runs/run_D2_DL_2026-11-30_13-19-15/cleaned_dataset.csv"
VECTORIZER_PKL_PATH = "C:/TU/deu/tez_v3/thesis_pipeline/DL/runs/run_D2_DL_2026-11-30_13-19-15/vectorizer.pkl"
MODELS_METRICS_JSON = "C:/TU/deu/tez_v3/thesis_pipeline/DL/runs/run_D2_DL_2026-11-30_13-19-15/auto_ML_results.json"
VIZ_OUTPUT_DIR = "C:/TU/deu/tez_v3/thesis_pipeline/DL/runs/run_D2_DL_2026-11-30_13-19-15/viz_outputs"

os.makedirs(VIZ_OUTPUT_DIR, exist_ok=True)

# Loaded data variables
X_test = None
y_test = None
df_clean = None
vectorizer = None
metrics = {}

# Output files tracking
output_json = {
    "ok": True,
    "viz_output_dir": VIZ_OUTPUT_DIR,
    "shap_plots": [],
    "error_analysis_plots": {},
    "error_summary_csv": os.path.join(VIZ_OUTPUT_DIR, "error_analysis_summary.csv").replace("\\", "/"),
    "wordcloud_comparison_plot": os.path.join(VIZ_OUTPUT_DIR, "wordcloud_comparison.png").replace("\\", "/"),
    "wordcloud_phishing_plot": os.path.join(VIZ_OUTPUT_DIR, "wordcloud_phishing.png").replace("\\", "/"),
    "wordcloud_legit_plot": os.path.join(VIZ_OUTPUT_DIR, "wordcloud_legit.png").replace("\\", "/"),
    "tsne_plot": os.path.join(VIZ_OUTPUT_DIR, "tsne_embedding.png").replace("\\", "/"),
    "calibration_plot": os.path.join(VIZ_OUTPUT_DIR, "calibration_curve.png").replace("\\", "/")
}

# --- Load Data ---
print("[INFO] Loading data...")
try:
    if MODE == "ML":
        X_test = scipy.sparse.load_npz(TEST_FEATURES_PATH)
    else:
        X_test = np.load(TEST_FEATURES_PATH)
    
    y_test = np.ravel(np.load(TEST_LABELS_PATH)).astype(int)
    print(f"[INFO] Loaded X_test shape: {X_test.shape}, y_test shape: {y_test.shape}")
except Exception as e:
    print(f"[ERROR] Failed to load features/labels: {e}", file=sys.stderr)
    sys.exit(1)

try:
    df_clean = pd.read_csv(CLEANED_DATASET_PATH)
    print(f"[INFO] Loaded cleaned dataset. Rows: {len(df_clean)}")
except Exception as e:
    print(f"[WARN] Failed to load dataset: {e}", file=sys.stderr)

try:
    if os.path.exists(VECTORIZER_PKL_PATH):
        vectorizer = joblib.load(VECTORIZER_PKL_PATH)
        print("[INFO] Loaded vectorizer.")
except Exception as e:
    print(f"[WARN] Failed to load vectorizer: {e}", file=sys.stderr)

try:
    with open(MODELS_METRICS_JSON, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    print("[INFO] Loaded models metrics.")
except Exception as e:
    print(f"[WARN] Failed to load metrics JSON: {e}", file=sys.stderr)

if MODE == "DL":
    import torch
    import torch.nn as nn
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Thesis Visualizer PyTorch device: {device}")
    
    # Import auto_DL_models module if available
    models_dir_abs = os.path.abspath(MODELS_DIR)
    if models_dir_abs not in sys.path:
        sys.path.insert(0, models_dir_abs)
    try:
        from auto_DL_models import *
    except ImportError:
        pass

def load_model_by_name(name):
    try:
        if MODE == "ML":
            path = os.path.join(MODELS_DIR, f"{name}.pkl")
            if not os.path.exists(path):
                alt_name = name.split()[0].lower()
                path = os.path.join(MODELS_DIR, f"{alt_name}.pkl")
            return joblib.load(path)
        else:
            # DL Mode: Check for .pt or .h5
            path_pt = os.path.join(MODELS_DIR, f"{name}.pt")
            path_h5 = os.path.join(MODELS_DIR, f"{name}.h5")
            path = path_pt if os.path.exists(path_pt) else path_h5
            
            if not os.path.exists(path):
                alt_name = name.split()[0].lower()
                path_pt_alt = os.path.join(MODELS_DIR, f"{alt_name}.pt")
                path_h5_alt = os.path.join(MODELS_DIR, f"{alt_name}.h5")
                path = path_pt_alt if os.path.exists(path_pt_alt) else path_h5_alt
                
            # Try loading as PyTorch model first
            try:
                model = torch.load(path, map_location=device, weights_only=False)
                if isinstance(model, nn.Module) or hasattr(model, 'eval'):
                    model.to(device)
                    model.eval()
                    return model
            except Exception:
                pass
                
            # Fallback to Keras
            import tensorflow as tf
            return tf.keras.models.load_model(path, compile=False)
    except Exception as e:
        print(f"[WARN] Failed to load model {name}: {e}", file=sys.stderr)
        return None

# Helper to make predictions robustly
def predict_model(model, name, features):
    if MODE == "ML":
        if name in ["GaussianNB", "auto_model"]:
            features_dense = features.toarray()
            preds = model.predict(features_dense)
        else:
            preds = model.predict(features)
        return preds
    else:
        # DL predicts probabilities
        if isinstance(model, torch.nn.Module) or hasattr(model, 'eval'):
            feat_tensor = torch.tensor(features, dtype=torch.long)
            all_probs = []
            with torch.no_grad():
                for i in range(0, len(feat_tensor), 512):
                    batch_x = feat_tensor[i:i+512].to(device)
                    outputs = model(batch_x)
                    if outputs.shape[-1] == 1:
                        probs = outputs.squeeze(-1)
                    else:
                        probs = torch.softmax(outputs, dim=-1)[:, 1]
                    all_probs.append(probs.cpu().numpy())
            probs = np.concatenate(all_probs).ravel()
        else:
            probs = model.predict(features, verbose=0).ravel()
        return (probs >= 0.5).astype(int)


# Best DL model = highest mean VALIDATION accuracy (at each seed's best epoch), read from history.json. Never chosen from test results.
def select_best_dl_model():
    # Order: (1) "best_model" written by the training step into seed_results.json (validation-based),
    # (2) recomputed from history.json. NEVER from test metrics: if both fail, stop loudly.
    run_dir_ = os.path.dirname(os.path.abspath(MODELS_DIR))
    try:
        with open(os.path.join(run_dir_, "seed_results.json"), "r", encoding="utf-8") as sf:
            bm = json.load(sf).get("best_model")
        if bm:
            print(f"[INFO] Best DL model (validation-based, from seed_results.json): {bm}")
            return bm
    except Exception as ex:
        print(f"[WARN] seed_results.json has no usable best_model: {ex}", file=sys.stderr)
    try:
        with open(os.path.join(run_dir_, "history.json"), "r", encoding="utf-8") as hf:
            hist = json.load(hf)
        scores = {}
        for mname, seeds_d in hist.items():
            vals = []
            for sd in seeds_d.values():
                be = int(sd["best_epoch"])
                vals.append(float(sd["epochs"][be - 1]["val_accuracy"]))
            scores[mname] = float(np.mean(vals))
        best = max(scores, key=scores.get)
        print(f"[INFO] Best DL model (validation-based, from history.json): {best} ({scores[best]:.5f})")
        return best
    except Exception as ex:
        raise RuntimeError(f"cannot select the best DL model from validation results (history.json unusable: {ex}); refusing to fall back to test metrics")

# Helper to get predict probabilities robustly
def predict_proba_model(model, name, features):
    if MODE == "ML":
        if name in ["GaussianNB", "auto_model"]:
            features_dense = features.toarray()
            if hasattr(model, "predict_proba"):
                return model.predict_proba(features_dense)[:, 1]
        else:
            if hasattr(model, "predict_proba"):
                return model.predict_proba(features)[:, 1]
        
        # LinearSVC / SGD(hinge) give margins, not probabilities: no calibration curve (logged by the caller)
        return None
    else:
        if isinstance(model, nn.Module) or hasattr(model, 'eval'):
            model.to(device)
            model.eval()
            feat_tensor = torch.tensor(features, dtype=torch.long)
            all_probs = []
            with torch.no_grad():
                for i in range(0, len(feat_tensor), 512):
                    batch_x = feat_tensor[i:i+512].to(device)
                    outputs = model(batch_x)
                    if outputs.shape[-1] == 1:
                        probs = outputs.squeeze(-1)
                    else:
                        probs = torch.softmax(outputs, dim=-1)[:, 1]
                    all_probs.append(probs.cpu().numpy())
            return np.concatenate(all_probs).ravel()
        elif hasattr(model, "predict"):
            return model.predict(features, verbose=0).ravel()
        return None

# --- TASK 1: SHAP ---
print("[INFO] TASK 1: Starting SHAP feature importance...")
try:
    import shap
    if MODE == "ML":
        # Trees: RandomForestClassifier, auto_model (HistGradientBoosting)
        shap_models = ["RandomForestClassifier", "auto_model"]
        for s_name in shap_models:
            model = load_model_by_name(s_name)
            if model is not None:
                try:
                    # SPEC 7.3: up to 300 test emails, seeded random sample (seed 42).
                    # Exact TreeSHAP on a fully grown random forest is very slow (D2: hours), so a fixed
                    # time budget decides how many of the 300 are explained. n and seconds are logged.
                    import time as _time
                    SHAP_BUDGET_S = 1200
                    n_target = min(300, X_test.shape[0])
                    order = np.random.RandomState(42).permutation(X_test.shape[0])[:n_target]
                    # float32: sklearn trees compare float32 thresholds; float64 input can send a sample down a
                    # different branch than the model does and breaks SHAP additivity.
                    X_all_dense = X_test[order].toarray().astype(np.float32)
                    if hasattr(model, "estimators_"):
                        # Random forest: fully grown trees (depth ~300) make the default path-dependent TreeSHAP overflow
                        # (additivity gap 1e+137 on D2). Interventional TreeSHAP with a fixed TRAIN background is exact and
                        # additive. Background: 100 TRAIN rows, seeded (seed 42). Test rows are never used as background.
                        X_train_bg = scipy.sparse.load_npz(os.path.join(os.path.dirname(TEST_FEATURES_PATH), "X_train.npz")).tocsr()
                        bg_idx = np.random.RandomState(42).choice(X_train_bg.shape[0], min(100, X_train_bg.shape[0]), replace=False)
                        background = X_train_bg[bg_idx].toarray().astype(np.float32)
                        del X_train_bg
                        explainer = shap.TreeExplainer(model, data=background, feature_perturbation="interventional")
                        shap_method = "interventional (100 seeded train rows as background)"
                    else:
                        explainer = shap.TreeExplainer(model)
                        shap_method = "tree_path_dependent"
                    n_pilot = min(5, n_target)
                    t0 = _time.perf_counter()
                    explainer.shap_values(X_all_dense[:n_pilot], check_additivity=False)
                    per_sample = max((_time.perf_counter() - t0) / n_pilot, 1e-6)
                    n_use = int(min(n_target, max(n_pilot, SHAP_BUDGET_S // per_sample)))
                    print(f"[INFO] SHAP {s_name}: {per_sample:.2f} s/sample -> explaining {n_use} of {n_target} samples (budget {SHAP_BUDGET_S}s)")
                    X_sample_dense = X_all_dense[:n_use]
                    t0 = _time.perf_counter()
                    # additivity is verified explicitly below (gap is measured and reported, not skipped silently)
                    shap_values = explainer.shap_values(X_sample_dense, check_additivity=False)
                    shap_seconds = _time.perf_counter() - t0

                    # For binary classification, shap_values can be list of arrays or single array
                    if isinstance(shap_values, list) and len(shap_values) > 1:
                        # RF shap_values is a list for [class 0, class 1]
                        shap_values_to_plot = shap_values[1]
                    elif hasattr(shap_values, 'ndim') and shap_values.ndim == 3:
                        shap_values_to_plot = shap_values[:, :, 1]
                    else:
                        shap_values_to_plot = shap_values

                    # additivity check: sum(SHAP) + expected value must equal the model output
                    try:
                        ev = np.ravel(explainer.expected_value)
                        base = float(ev[1] if len(ev) > 1 else ev[0])
                        if hasattr(model, "estimators_") and hasattr(model, "predict_proba"):
                            out = model.predict_proba(X_sample_dense)[:, 1]      # RF: probability
                        else:
                            out = model.decision_function(X_sample_dense) if hasattr(model, "decision_function") \
                                else model._raw_predict(X_sample_dense).ravel()   # HistGB: raw log-odds
                        gap = float(np.max(np.abs(np.asarray(shap_values_to_plot).sum(axis=1) + base - np.ravel(out))))
                    except Exception as gex:
                        gap = None
                        print(f"[WARN] SHAP additivity gap could not be computed for {s_name}: {gex}", file=sys.stderr)
                    output_json.setdefault("shap_info", {})[s_name] = {
                        "n_samples": int(n_use), "n_target": int(n_target), "seconds": round(shap_seconds, 1),
                        "budget_s": SHAP_BUDGET_S, "max_additivity_gap": gap, "method": shap_method}
                    print(f"[INFO] SHAP {s_name}: n={n_use}, {shap_seconds:.0f}s, max additivity gap={gap}")
                    if gap is None or not np.isfinite(gap) or gap > 1e-2:
                        # a plot built from non-additive SHAP values would be misleading: do not draw it
                        raise RuntimeError(f"SHAP additivity check failed for {s_name} (gap={gap}); plot not saved")

                    feature_names = None
                    if isinstance(vectorizer, dict) and 'tfidf' in vectorizer:
                        feature_names = list(vectorizer['tfidf'].get_feature_names_out()) + list(vectorizer.get('meta_columns', []))
                    elif vectorizer is not None and hasattr(vectorizer, 'get_feature_names_out'):
                        feature_names = list(vectorizer.get_feature_names_out())
                    if feature_names is not None and len(feature_names) != X_sample_dense.shape[1]:
                        print(f"[WARN] SHAP feature name count {len(feature_names)} != {X_sample_dense.shape[1]}; names dropped", file=sys.stderr)
                        feature_names = None
                        
                    plt.figure(figsize=(10, 6))
                    shap.summary_plot(shap_values_to_plot, X_sample_dense, feature_names=feature_names, max_display=15, show=False)
                    plt.title(f"SHAP Feature Importance - {s_name}", fontsize=14)
                    
                    plot_path = os.path.join(VIZ_OUTPUT_DIR, f"shap_{s_name}.png").replace("\\", "/")
                    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
                    plt.close()
                    
                    output_json["shap_plots"].append(plot_path)
                    print(f"[INFO] Saved SHAP plot for {s_name} to {plot_path}")
                except Exception as ex:
                    print(f"[WARN] SHAP error for model {s_name}: {ex}", file=sys.stderr)
    else:
        # DL feature importance: WORD-LEVEL OCCLUSION on the best DL model (selected on validation accuracy).
        # For every test email, each distinct word is replaced by PAD (id 0) everywhere it occurs and the change in the
        # model's phishing probability is recorded. Importances are aggregated per word over the explained emails.
        # (Attribution on raw token positions, as in the earlier version, says nothing about which WORDS matter.)
        best_dl_name = select_best_dl_model()
        model = load_model_by_name(best_dl_name)
        if model is not None:
            try:
                t_occ = time.time()
                tok = vectorizer.get("tokenizer") if isinstance(vectorizer, dict) else None
                if tok is None or not hasattr(tok, "index_word"):
                    raise RuntimeError("tokenizer with index_word not found in vectorizer.pkl")
                idx_word = tok.index_word
                rng_occ = np.random.RandomState(42)
                n_use = min(300, X_test.shape[0])
                sel = rng_occ.permutation(X_test.shape[0])[:n_use]
                Xs = np.asarray(X_test)[sel].astype(np.int64)
                base = predict_proba_model(model, best_dl_name, Xs)
                agg_abs, agg_signed, agg_cnt = {}, {}, {}
                for r in range(Xs.shape[0]):
                    row = Xs[r]
                    uniq = [int(t) for t in np.unique(row) if t != 0]
                    if not uniq:
                        continue
                    batch = np.repeat(row[None, :], len(uniq), axis=0)
                    for j, t in enumerate(uniq):
                        batch[j, batch[j] == t] = 0
                    p_occ = predict_proba_model(model, best_dl_name, batch)
                    delta = float(base[r]) - p_occ  # >0: the word pushes the email toward phishing
                    for j, t in enumerate(uniq):
                        agg_abs[t] = agg_abs.get(t, 0.0) + abs(float(delta[j]))
                        agg_signed[t] = agg_signed.get(t, 0.0) + float(delta[j])
                        agg_cnt[t] = agg_cnt.get(t, 0) + 1
                MIN_EMAILS = 5
                rows = []
                for t, c in agg_cnt.items():
                    w = idx_word.get(t, str(t))
                    if c >= MIN_EMAILS and w != "<OOV>":
                        rows.append((w, agg_abs[t] / c, agg_signed[t] / c, c))
                rows.sort(key=lambda z: z[1], reverse=True)
                top = rows[:20]
                if not top:
                    raise RuntimeError("no word reached the minimum email count")

                top_plot = top[::-1]
                colors = ['crimson' if r[2] > 0 else 'steelblue' for r in top_plot]
                plt.figure(figsize=(10, 7))
                plt.barh([r[0] for r in top_plot], [r[1] for r in top_plot], color=colors)
                plt.xlabel("Mean |change in phishing probability| when the word is removed", fontsize=12)
                plt.title(f"Word importance by occlusion ({best_dl_name}, {n_use} test emails)\nred: pushes toward phishing, blue: toward legitimate", fontsize=13)
                plt.grid(True, axis='x', alpha=0.3)
                plot_path = os.path.join(VIZ_OUTPUT_DIR, "shap_dl_best_model.png").replace("\\", "/")
                plt.savefig(plot_path, dpi=150, bbox_inches='tight')
                plt.close()
                output_json["shap_plots"].append(plot_path)
                output_json["dl_importance_info"] = {
                    "model": best_dl_name, "method": "word occlusion (word -> PAD)", "n_samples": int(n_use),
                    "min_emails_per_word": MIN_EMAILS, "seconds": round(time.time() - t_occ, 1),
                    "top_words": [{"word": r[0], "mean_abs_delta": round(r[1], 5), "mean_signed_delta": round(r[2], 5), "emails": int(r[3])} for r in top]
                }
                with open(os.path.join(VIZ_OUTPUT_DIR, "dl_word_importance.json"), "w", encoding="utf-8") as jf:
                    json.dump(output_json["dl_importance_info"], jf, indent=2)
                print(f"[INFO] Saved DL word-importance plot to {plot_path} ({round(time.time() - t_occ, 1)} s)")
            except Exception as ex:
                print(f"[WARN] DL word-importance failed: {ex}", file=sys.stderr)
except Exception as e:
    print(f"[WARN] SHAP execution skipped or failed: {e}", file=sys.stderr)


# --- TASK 2: Error Analysis ---
print("[INFO] TASK 2: Error Analysis skipped by user request.")


# --- TASK 3: Word Cloud ---
print("[INFO] TASK 3: Starting Word Cloud...")
try:
    from wordcloud import WordCloud
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    
    if df_clean is not None:
        # Detect text/label columns again
        text_col = None
        for col in ["text_combined", "Email Text", "text", "body", "message", "content", "email", "mail"]:
            if col in df_clean.columns:
                text_col = col
                break
        label_col = None
        for col in ["label", "Email Type", "labels", "target", "Category", "class", "y"]:
            if col in df_clean.columns:
                label_col = col
                break
                
        # Split texts
        phishing_df = df_clean[df_clean[label_col].astype(str).str.contains('1|phish|spam|malicious', case=False, na=False)]
        legit_df = df_clean[~df_clean.index.isin(phishing_df.index)]
        
        phishing_text = " ".join(phishing_df[text_col].fillna("").astype(str).values)
        legit_text = " ".join(legit_df[text_col].fillna("").astype(str).values)
        
        # Define stopwords
        custom_stopwords = set(ENGLISH_STOP_WORDS).union({"subject", "re", "email", "cc", "hpl", "ect", "enron", "hou", "com"})
        
        # WordCloud for Phishing
        wc_phish = WordCloud(width=800, height=600, background_color='black', colormap='autumn', stopwords=custom_stopwords, max_words=100).generate(phishing_text)
        wc_phish.to_file(output_json["wordcloud_phishing_plot"])
        
        # WordCloud for Legit
        wc_legit = WordCloud(width=800, height=600, background_color='white', colormap='winter', stopwords=custom_stopwords, max_words=100).generate(legit_text)
        wc_legit.to_file(output_json["wordcloud_legit_plot"])
        
        # Comparison Side-by-side
        fig, axes = plt.subplots(1, 2, figsize=(16, 8))
        axes[0].imshow(wc_phish, interpolation='bilinear')
        axes[0].set_title("Phishing Emails - Top Words", fontsize=16, color='red', fontweight='bold')
        axes[0].axis('off')
        
        axes[1].imshow(wc_legit, interpolation='bilinear')
        axes[1].set_title("Legitimate Emails - Top Words", fontsize=16, color='blue', fontweight='bold')
        axes[1].axis('off')
        
        plt.suptitle("Word Cloud Comparison - Phishing vs Legitimate", fontsize=20, fontweight='bold', y=0.95)
        plt.tight_layout()
        plt.savefig(output_json["wordcloud_comparison_plot"], dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[INFO] Saved Word Cloud comparison to {output_json['wordcloud_comparison_plot']}")
except Exception as e:
    print(f"[WARN] Word Cloud task failed: {e}", file=sys.stderr)


# --- TASK 4: t-SNE Embedding ---
print("[INFO] TASK 4: Starting t-SNE embedding visualization...")
try:
    # We sample 1000 items
    sample_size = min(1000, len(y_test))
    np.random.seed(42)
    indices = np.random.choice(len(y_test), sample_size, replace=False)
    
    y_sample = y_test[indices]
    
    if MODE == "ML":
        X_sample = X_test[indices]
        # Dimensions reduction first
        svd = TruncatedSVD(n_components=min(50, X_sample.shape[1] - 1), random_state=42)
        X_reduced = svd.fit_transform(X_sample)
    else:
        # DL mode: load best model and extract embeddings from second-to-last layer
        X_sample = X_test[indices]
        best_dl_name = select_best_dl_model()
        model = load_model_by_name(best_dl_name)
        if model is not None:
            try:
                # PyTorch: capture the input of the last nn.Linear layer (the learned email representation)
                last_linear = [m for m in model.modules() if isinstance(m, nn.Linear)][-1]
                captured = []
                handle = last_linear.register_forward_pre_hook(lambda mod, inp: captured.append(inp[0].detach().cpu().numpy()))
                feat_tensor = torch.tensor(X_sample, dtype=torch.long)
                model.eval()
                with torch.no_grad():
                    for i in range(0, len(feat_tensor), 256):
                        model(feat_tensor[i:i+256].to(device))
                handle.remove()
                X_reduced = np.concatenate(captured, axis=0)
                if len(X_reduced.shape) == 3:
                    X_reduced = X_reduced.mean(axis=1)
                print(f"[INFO] t-SNE input: penultimate representation of {best_dl_name}, shape {X_reduced.shape}")
            except Exception as ex:
                raise RuntimeError(f"DL embedding extraction failed: {ex}. t-SNE on raw token ids is meaningless, so it is skipped.")
        else:
            raise RuntimeError("No DL model could be loaded for t-SNE; skipped.")
            
    # Apply TSNE
    tsne = TSNE(n_components=2, perplexity=30, random_state=42)
    X_tsne = tsne.fit_transform(X_reduced)
    
    # Plot
    plt.figure(figsize=(10, 8))
    plt.scatter(X_tsne[y_sample == 0, 0], X_tsne[y_sample == 0, 1], color='blue', label='Legitimate', alpha=0.6, s=25)
    plt.scatter(X_tsne[y_sample == 1, 0], X_tsne[y_sample == 1, 1], color='red', label='Phishing', alpha=0.6, s=25)
    plt.title(f"t-SNE of test emails ({'TF-IDF+meta, SVD-50' if MODE == 'ML' else 'penultimate layer of ' + str(best_dl_name)})", fontsize=16, fontweight='bold')
    plt.xlabel("t-SNE Dimension 1", fontsize=12)
    plt.ylabel("t-SNE Dimension 2", fontsize=12)
    plt.legend(fontsize=12, loc='best')
    plt.grid(True, alpha=0.3)
    
    plt.savefig(output_json["tsne_plot"], dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Saved t-SNE visualization to {output_json['tsne_plot']}")
except Exception as e:
    print(f"[WARN] t-SNE task failed: {e}", file=sys.stderr)


# --- TASK 5: Calibration Curve ---
print("[INFO] TASK 5: Starting Calibration Curve...")
try:
    plt.figure(figsize=(10, 8))
    plt.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")
    
    models_to_eval = []
    if MODE == "ML":
        models_to_eval = ["LogisticRegression", "MultinomialNB", "GaussianNB", "RandomForestClassifier", "LinearSVC", "SGDClassifier", "VotingClassifier", "auto_model"]
    else:
        models_to_eval = ["lstm", "bilstm", "gru", "cnn", "hybrid", "text_cnn", "stacked_lstm", "cnn_lstm", "auto_model"]
        
    has_curves = False
    
    for name in models_to_eval:
        model = load_model_by_name(name)
        if model is not None:
            try:
                y_prob = predict_proba_model(model, name, X_test)
                if y_prob is not None:
                    # Filter NaN or Infinite values
                    y_prob = np.clip(y_prob, 0.0, 1.0)
                    
                    fraction_of_positives, mean_predicted_value = calibration_curve(y_test, y_prob, n_bins=10)
                    
                    # Format model label
                    desc = ""
                    if name in metrics:
                        desc = metrics[name].get("description", "")
                    elif isinstance(metrics, list):
                        for m_item in metrics:
                            if m_item["model_name"] == name:
                                desc = m_item.get("description", "")
                                break
                                
                    label_name = name
                    if "Voting" in name or "hybrid" in name:
                        label_name = f"{name} (Hybrid)"
                    elif name == "auto_model":
                        label_name = f"auto_model (HistGB)" if MODE == "ML" else "auto_model (BiGRU+Attn)"
                        
                    plt.plot(mean_predicted_value, fraction_of_positives, "s-", label=label_name)
                    has_curves = True
                else:
                    print(f"[INFO] Calibration skipped for {name}: model has no predict_proba")
            except Exception as ex:
                print(f"[WARN] Calibration failed for {name}: {ex}", file=sys.stderr)
                
    if has_curves:
        plt.ylabel("Fraction of positives", fontsize=12)
        plt.xlabel("Mean predicted probability", fontsize=12)
        plt.ylim([-0.05, 1.05])
        plt.legend(loc="lower right", fontsize=10)
        plt.title(f"Calibration Curves - Probability Reliability ({MODE} Mode)", fontsize=16, fontweight='bold')
        plt.grid(True, alpha=0.3)
        
        plt.savefig(output_json["calibration_plot"], dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[INFO] Saved Calibration Curve to {output_json['calibration_plot']}")
    else:
        plt.close()
        output_json["calibration_plot"] = None
        print("[WARN] No calibration curves plotted.")
except Exception as e:
    print(f"[WARN] Calibration Curve task failed: {e}", file=sys.stderr)


# --- Print Final Output ---
print("<<<JSON_START>>>")
print(json.dumps(output_json, indent=2))
print("<<<JSON_END>>>")