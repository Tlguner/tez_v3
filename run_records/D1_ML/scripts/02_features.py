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

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

output_dir = r"C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_18-42-28"
data_path = os.path.join(output_dir, "cleaned_dataset.csv")

df = pd.read_csv(data_path)
df['text'] = df['text'].fillna('')

idx = np.arange(len(df))

train_idx, test_idx = train_test_split(
    idx,
    test_size=0.2,
    stratify=df['label'],
    random_state=SEED,
    shuffle=True
)

y_train_all = df['label'].iloc[train_idx].values
_, val_pos = train_test_split(
    np.arange(len(train_idx)),
    test_size=0.1,
    stratify=y_train_all,
    random_state=SEED,
    shuffle=True
)

train_texts = set(df['text'].iloc[train_idx])
test_texts = set(df['text'].iloc[test_idx])
overlap = train_texts.intersection(test_texts)
assert len(overlap) == 0, f"Data leakage detected: {len(overlap)} duplicate text(s) found across train and test splits."

np.save(os.path.join(output_dir, "train_idx.npy"), train_idx)
np.save(os.path.join(output_dir, "val_idx.npy"), val_pos)
np.save(os.path.join(output_dir, "test_idx.npy"), test_idx)

split_info = {
    "seed": SEED,
    "train": int(len(train_idx)),
    "val": int(len(val_pos)),
    "test": int(len(test_idx)),
    "fit_on": "train_only"
}
with open(os.path.join(output_dir, "split_info.json"), "w") as f:
    json.dump(split_info, f, indent=2)

train_df = df.iloc[train_idx]
test_df = df.iloc[test_idx]

meta_columns = ['url_count', 'has_ip', 'urgency_score', 'has_html']

tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
X_train_tfidf = tfidf.fit_transform(train_df['text'])
X_test_tfidf = tfidf.transform(test_df['text'])

scaler = MinMaxScaler()
X_train_meta = scaler.fit_transform(train_df[meta_columns].values)
X_test_meta = scaler.transform(test_df[meta_columns].values)

X_train = scipy.sparse.hstack([X_train_tfidf, scipy.sparse.csr_matrix(X_train_meta)]).tocsr()
X_test = scipy.sparse.hstack([X_test_tfidf, scipy.sparse.csr_matrix(X_test_meta)]).tocsr()

y_train = train_df['label'].values
y_test = test_df['label'].values

vectorizer_data = {
    'tfidf': tfidf,
    'scaler': scaler,
    'meta_columns': meta_columns
}

vectorizer_path = os.path.join(output_dir, "vectorizer.pkl")
with open(vectorizer_path, "wb") as f:
    pickle.dump(vectorizer_data, f)

X_train_path = os.path.join(output_dir, "X_train.npz")
X_test_path = os.path.join(output_dir, "X_test.npz")

with open(X_train_path, "wb") as f:
    scipy.sparse.save_npz(f, X_train)

with open(X_test_path, "wb") as f:
    scipy.sparse.save_npz(f, X_test)

y_train_path = os.path.join(output_dir, "y_train.npy")
y_test_path = os.path.join(output_dir, "y_test.npy")

np.save(y_train_path, y_train)
np.save(y_test_path, y_test)

result_json = {
  "ok": True,
  "mode": "ML",
  "train_shape": list(X_train.shape),
  "test_shape": list(X_test.shape),
  "features_npy_path": "C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_18-42-28/X_train.npz",
  "labels_npy_path": "C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_18-42-28/y_train.npy",
  "vectorizer_pkl_path": "C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_18-42-28/vectorizer.pkl",
  "test_features_path": "C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_18-42-28/X_test.npz",
  "test_labels_path": "C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_18-42-28/y_test.npy",
  "split": split_info
}

print("<<<JSON_START>>>")
print(json.dumps(result_json, indent=2))
print("<<<JSON_END>>>")
