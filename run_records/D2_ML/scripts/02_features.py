import os
import random
import pickle
import json
import numpy as np
import pandas as pd
import scipy.sparse
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler

# Set SEED at top of script
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

def main():
    cleaned_dataset_path = 'C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D2_ML_2026-11-29_02-38-30/cleaned_dataset.csv'
    output_dir = 'C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D2_ML_2026-11-29_02-38-30'
    os.makedirs(output_dir, exist_ok=True)

    # Load cleaned dataset without reordering rows
    df = pd.read_csv(cleaned_dataset_path)
    df['text'] = df['text'].fillna('').astype(str)

    idx = np.arange(len(df))

    # Test split
    train_idx, test_idx = train_test_split(
        idx,
        test_size=0.2,
        stratify=df['label'],
        random_state=SEED,
        shuffle=True
    )

    # Validation positions inside training set
    y_train_all = df['label'].iloc[train_idx].values
    _, val_pos = train_test_split(
        np.arange(len(train_idx)),
        test_size=0.1,
        stratify=y_train_all,
        random_state=SEED,
        shuffle=True
    )

    # Data leakage check: ASSERT no 'text' value occurs in both train and test rows
    train_texts = set(df['text'].iloc[train_idx])
    test_texts = set(df['text'].iloc[test_idx])
    overlap = train_texts.intersection(test_texts)
    assert len(overlap) == 0, f"Data leakage detected! {len(overlap)} text values occur in both train and test splits."

    # Fit TF-IDF on training texts only
    tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
    train_tfidf = tfidf.fit_transform(df['text'].iloc[train_idx])
    test_tfidf = tfidf.transform(df['text'].iloc[test_idx])

    # Fit MinMaxScaler on metadata columns from training set only
    meta_columns = ['url_count', 'has_ip', 'urgency_score', 'has_html']
    scaler = MinMaxScaler()
    train_meta_scaled = scaler.fit_transform(df[meta_columns].iloc[train_idx])
    test_meta_scaled = scaler.transform(df[meta_columns].iloc[test_idx])

    # Horizontally stack TF-IDF and metadata
    X_train_sparse = scipy.sparse.hstack([train_tfidf, scipy.sparse.csr_matrix(train_meta_scaled)]).tocsr()
    X_test_sparse = scipy.sparse.hstack([test_tfidf, scipy.sparse.csr_matrix(test_meta_scaled)]).tocsr()

    y_train = df['label'].iloc[train_idx].values
    y_test = df['label'].iloc[test_idx].values

    # Save vectorizer dictionary
    vectorizer_pkl_path = os.path.join(output_dir, 'vectorizer.pkl')
    vectorizer_dict = {
        'tfidf': tfidf,
        'scaler': scaler,
        'meta_columns': meta_columns
    }
    with open(vectorizer_pkl_path, 'wb') as f:
        pickle.dump(vectorizer_dict, f)

    # Save feature matrices
    X_train_path = os.path.join(output_dir, 'X_train.npz')
    X_test_path = os.path.join(output_dir, 'X_test.npz')
    with open(X_train_path, 'wb') as f:
        scipy.sparse.save_npz(f, X_train_sparse)
    with open(X_test_path, 'wb') as f:
        scipy.sparse.save_npz(f, X_test_sparse)

    # Save label arrays
    y_train_path = os.path.join(output_dir, 'y_train.npy')
    y_test_path = os.path.join(output_dir, 'y_test.npy')
    np.save(y_train_path, y_train)
    np.save(y_test_path, y_test)

    # Save split indices
    train_idx_path = os.path.join(output_dir, 'train_idx.npy')
    val_idx_path = os.path.join(output_dir, 'val_idx.npy')
    test_idx_path = os.path.join(output_dir, 'test_idx.npy')
    np.save(train_idx_path, train_idx)
    np.save(val_idx_path, val_pos)
    np.save(test_idx_path, test_idx)

    # Save split info JSON
    split_info_path = os.path.join(output_dir, 'split_info.json')
    split_info = {
        "seed": SEED,
        "train": int(len(train_idx)),
        "val": int(len(val_pos)),
        "test": int(len(test_idx)),
        "fit_on": "train_only"
    }
    with open(split_info_path, 'w') as f:
        json.dump(split_info, f, indent=2)

    # Output final JSON summary
    result_json = {
        "ok": True,
        "mode": "ML",
        "train_shape": list(X_train_sparse.shape),
        "test_shape": list(X_test_sparse.shape),
        "features_npy_path": X_train_path.replace('\\', '/'),
        "labels_npy_path": y_train_path.replace('\\', '/'),
        "vectorizer_pkl_path": vectorizer_pkl_path.replace('\\', '/'),
        "test_features_path": X_test_path.replace('\\', '/'),
        "test_labels_path": y_test_path.replace('\\', '/'),
        "split": {
            "seed": SEED,
            "train": int(len(train_idx)),
            "val": int(len(val_pos)),
            "test": int(len(test_idx)),
            "fit_on": "train_only"
        }
    }

    print("<<<JSON_START>>>")
    print(json.dumps(result_json, indent=2))
    print("<<<JSON_END>>>")

if __name__ == '__main__':
    main()
