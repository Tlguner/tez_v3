import os
import random
import json
import pickle
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

def main():
    data_path = 'C:/TU/deu/tez_v3/thesis_pipeline/DL/runs/run_D2_DL_2026-11-30_13-19-15/cleaned_dataset.csv'
    run_dir = 'C:/TU/deu/tez_v3/thesis_pipeline/DL/runs/run_D2_DL_2026-11-30_13-19-15'
    
    df = pd.read_csv(data_path)
    df['text'] = df['text'].fillna('').astype(str)
    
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
    assert len(overlap) == 0, f"Data leakage error: {len(overlap)} text values present in both train and test sets!"
    
    num_words = 15000
    maxlen = 400
    padding = 'pre'
    truncating = 'post'
    
    tokenizer = Tokenizer(num_words=num_words, oov_token='<OOV>')
    tokenizer.fit_on_texts(df['text'].iloc[train_idx])
    
    X_train_seq = tokenizer.texts_to_sequences(df['text'].iloc[train_idx])
    X_test_seq = tokenizer.texts_to_sequences(df['text'].iloc[test_idx])
    
    X_train_dl = pad_sequences(X_train_seq, maxlen=maxlen, padding=padding, truncating=truncating)
    X_test_dl = pad_sequences(X_test_seq, maxlen=maxlen, padding=padding, truncating=truncating)
    
    y_train_dl = df['label'].iloc[train_idx].values
    y_test_dl = df['label'].iloc[test_idx].values
    
    np.save(os.path.join(run_dir, 'train_idx.npy'), train_idx)
    np.save(os.path.join(run_dir, 'val_idx.npy'), val_pos)
    np.save(os.path.join(run_dir, 'test_idx.npy'), test_idx)
    
    split_info = {
        "seed": SEED,
        "train_size": int(len(train_idx)),
        "val_size": int(len(val_pos)),
        "test_size": int(len(test_idx)),
        "fit_on": "train_only"
    }
    with open(os.path.join(run_dir, 'split_info.json'), 'w') as f:
        json.dump(split_info, f, indent=2)
        
    vectorizer_dict = {
        'tokenizer': tokenizer,
        'maxlen': maxlen,
        'num_words': num_words,
        'padding': padding,
        'truncating': truncating
    }
    vectorizer_path = os.path.join(run_dir, 'vectorizer.pkl')
    with open(vectorizer_path, 'wb') as f:
        pickle.dump(vectorizer_dict, f)
        
    X_train_path = os.path.join(run_dir, 'X_train.npy')
    X_test_path = os.path.join(run_dir, 'X_test.npy')
    y_train_path = os.path.join(run_dir, 'y_train.npy')
    y_test_path = os.path.join(run_dir, 'y_test.npy')
    
    np.save(X_train_path, X_train_dl)
    np.save(X_test_path, X_test_dl)
    np.save(y_train_path, y_train_dl)
    np.save(y_test_path, y_test_dl)
    
    output_json = {
        "ok": True,
        "mode": "DL",
        "train_shape": list(X_train_dl.shape),
        "test_shape": list(X_test_dl.shape),
        "features_npy_path": X_train_path.replace("\\", "/"),
        "labels_npy_path": y_train_path.replace("\\", "/"),
        "vectorizer_pkl_path": vectorizer_path.replace("\\", "/"),
        "test_features_path": X_test_path.replace("\\", "/"),
        "test_labels_path": y_test_path.replace("\\", "/"),
        "split": {
            "seed": SEED,
            "train": int(len(train_idx)),
            "val": int(len(val_pos)),
            "test": int(len(test_idx)),
            "fit_on": "train_only"
        }
    }
    
    print("<<<JSON_START>>>")
    print(json.dumps(output_json, indent=2))
    print("<<<JSON_END>>>")

if __name__ == '__main__':
    main()
