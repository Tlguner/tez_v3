import os
import random
import pickle
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

run_dir = "C:/TU/deu/tez_v3/thesis_pipeline/DL/runs/run_D1_DL_2026-11-29_20-11-28"
dataset_path = os.path.join(run_dir, "cleaned_dataset.csv")

# 1. Load dataset
df = pd.read_csv(dataset_path)
df['text'] = df['text'].fillna('')

idx = np.arange(len(df))

# 2. Train-Test split
train_idx, test_idx = train_test_split(
    idx,
    test_size=0.2,
    stratify=df['label'],
    random_state=SEED,
    shuffle=True
)

# 3. Validation positions inside training split
y_train_all = df['label'].iloc[train_idx].values
_, val_pos = train_test_split(
    np.arange(len(train_idx)),
    test_size=0.1,
    stratify=y_train_all,
    random_state=SEED,
    shuffle=True
)

# 4. Assert text uniqueness across train and test sets to prevent leakage
train_texts = set(df['text'].iloc[train_idx])
test_texts = set(df['text'].iloc[test_idx])
overlap = train_texts.intersection(test_texts)
assert len(overlap) == 0, f"Data leakage detected: {len(overlap)} text values present in both train and test splits."

# 5. Save index files and split info
np.save(os.path.join(run_dir, "train_idx.npy"), train_idx)
np.save(os.path.join(run_dir, "val_idx.npy"), val_pos)
np.save(os.path.join(run_dir, "test_idx.npy"), test_idx)

val_count = int(len(val_pos))
train_count = int(len(train_idx) - val_count)
test_count = int(len(test_idx))

split_info = {
    "seed": SEED,
    "train": train_count,
    "val": val_count,
    "test": test_count,
    "fit_on": "train_only"
}

with open(os.path.join(run_dir, "split_info.json"), "w") as f:
    json.dump(split_info, f, indent=2)

# 6. DL Processing (Tokenizer + Sequence Padding)
tokenizer = Tokenizer(num_words=15000, oov_token='<OOV>')
tokenizer.fit_on_texts(df['text'].iloc[train_idx])

train_seqs = tokenizer.texts_to_sequences(df['text'].iloc[train_idx])
test_seqs = tokenizer.texts_to_sequences(df['text'].iloc[test_idx])

X_train_dl = pad_sequences(train_seqs, maxlen=400, padding='pre', truncating='post')
X_test_dl = pad_sequences(test_seqs, maxlen=400, padding='pre', truncating='post')

y_train_dl = df['label'].iloc[train_idx].values
y_test_dl = df['label'].iloc[test_idx].values

# 7. Save vectorizer
vectorizer_pkl_path = os.path.join(run_dir, "vectorizer.pkl").replace("\\", "/")
vectorizer_dict = {
    'tokenizer': tokenizer,
    'maxlen': 400,
    'num_words': 15000,
    'padding': 'pre',
    'truncating': 'post'
}
with open(vectorizer_pkl_path, 'wb') as f:
    pickle.dump(vectorizer_dict, f)

# 8. Save features and labels numpy arrays
features_npy_path = os.path.join(run_dir, "X_train.npy").replace("\\", "/")
test_features_path = os.path.join(run_dir, "X_test.npy").replace("\\", "/")
labels_npy_path = os.path.join(run_dir, "y_train.npy").replace("\\", "/")
test_labels_path = os.path.join(run_dir, "y_test.npy").replace("\\", "/")

np.save(features_npy_path, X_train_dl)
np.save(test_features_path, X_test_dl)
np.save(labels_npy_path, y_train_dl)
np.save(test_labels_path, y_test_dl)

# 9. Output execution result JSON
result = {
  "ok": True,
  "mode": "DL",
  "train_shape": [int(dim) for dim in X_train_dl.shape],
  "test_shape": [int(dim) for dim in X_test_dl.shape],
  "features_npy_path": features_npy_path,
  "labels_npy_path": labels_npy_path,
  "vectorizer_pkl_path": vectorizer_pkl_path,
  "test_features_path": test_features_path,
  "test_labels_path": test_labels_path,
  "split": split_info
}

print("<<<JSON_START>>>")
print(json.dumps(result, indent=2))
print("<<<JSON_END>>>")
