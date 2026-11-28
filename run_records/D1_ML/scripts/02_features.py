import os
import json
import pickle
import random
import numpy as np
import pandas as pd
import scipy.sparse
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler

# Set seeds for reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

def main():
    run_dir = r"C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_00-59-52"
    dataset_path = os.path.join(run_dir, "cleaned_dataset.csv")

    # Load cleaned dataset without reordering rows
    df = pd.read_csv(dataset_path)
    
    # Fill any potential NaNs in text column
    df['text'] = df['text'].fillna('')
    
    idx = np.arange(len(df))

    # Stratified Train/Test Split
    train_idx, test_idx = train_test_split(
        idx,
        test_size=0.2,
        stratify=df['label'],
        random_state=SEED,
        shuffle=True
    )

    # Validation positions within train_idx
    y_train_all = df['label'].iloc[train_idx].values
    _, val_pos = train_test_split(
        np.arange(len(train_idx)),
        test_size=0.1,
        stratify=y_train_all,
        random_state=SEED,
        shuffle=True
    )

    # Data Leakage Assertion: ensure no text occurs in both train and test sets
    train_texts = set(df['text'].iloc[train_idx])
    test_texts = set(df['text'].iloc[test_idx])
    overlap = train_texts.intersection(test_texts)
    assert len(overlap) == 0, f"Data leakage detected! {len(overlap)} text values overlap between train and test sets."

    # Fit TF-IDF on training text only
    tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
    X_train_tfidf = tfidf.fit_transform(df['text'].iloc[train_idx])
    X_test_tfidf = tfidf.transform(df['text'].iloc[test_idx])

    # Fit MinMaxScaler on metadata columns on training rows only
    meta_columns = ['url_count', 'has_ip', 'urgency_score', 'has_html']
    scaler = MinMaxScaler()
    X_train_meta = scaler.fit_transform(df[meta_columns].iloc[train_idx])
    X_test_meta = scaler.transform(df[meta_columns].iloc[test_idx])

    # Horizontally stack TF-IDF and metadata features
    X_train_ml = scipy.sparse.hstack([X_train_tfidf, X_train_meta]).tocsr()
    X_test_ml = scipy.sparse.hstack([X_test_tfidf, X_test_meta]).tocsr()

    # Extract target vectors
    y_train_ml = df['label'].iloc[train_idx].values
    y_test_ml = df['label'].iloc[test_idx].values

    # File paths setup
    train_idx_path = os.path.join(run_dir, "train_idx.npy")
    val_idx_path = os.path.join(run_dir, "val_idx.npy")
    test_idx_path = os.path.join(run_dir, "test_idx.npy")
    split_info_path = os.path.join(run_dir, "split_info.json")
    
    vectorizer_path = os.path.join(run_dir, "vectorizer.pkl")
    X_train_path = os.path.join(run_dir, "X_train.npz")
    X_test_path = os.path.join(run_dir, "X_test.npz")
    y_train_path = os.path.join(run_dir, "y_train.npy")
    y_test_path = os.path.join(run_dir, "y_test.npy")

    # Save split indices and metadata
    np.save(train_idx_path, train_idx)
    np.save(val_idx_path, val_pos)
    np.save(test_idx_path, test_idx)

    split_info = {
        "seed": SEED,
        "train": int(len(train_idx)),
        "val": int(len(val_pos)),
        "test": int(len(test_idx)),
        "fit_on": "train_only"
    }
    with open(split_info_path, 'w') as f:
        json.dump(split_info, f, indent=2)

    # Save vectorizer dictionary
    vectorizer_dict = {
        'tfidf': tfidf,
        'scaler': scaler,
        'meta_columns': meta_columns
    }
    with open(vectorizer_path, 'wb') as f:
        pickle.dump(vectorizer_dict, f)

    # Save feature matrices using scipy.sparse.save_npz
    with open(X_train_path, 'wb') as f:
        scipy.sparse.save_npz(f, X_train_ml)

    with open(X_test_path, 'wb') as f:
        scipy.sparse.save_npz(f, X_test_ml)

    # Save label arrays
    np.save(y_train_path, y_train_ml)
    np.save(y_test_path, y_test_ml)

    # Structured Output
    output_json = {
        "ok": True,
        "mode": "ML",
        "train_shape": [int(X_train_ml.shape[0]), int(X_train_ml.shape[1])],
        "test_shape": [int(X_test_ml.shape[0]), int(X_test_ml.shape[1])],
        "features_npy_path": X_train_path.replace("\\", "/"),
        "labels_npy_path": y_train_path.replace("\\", "/"),
        "vectorizer_pkl_path": vectorizer_path.replace("\\", "/"),
        "test_features_path": X_test_path.replace("\\", "/"),
        "test_labels_path": y_test_path.replace("\\", "/"),
        "split": split_info
    }

    print("<<<JSON_START>>>")
    print(json.dumps(output_json, indent=2))
    print("<<<JSON_END>>>")

if __name__ == "__main__":
    main()
