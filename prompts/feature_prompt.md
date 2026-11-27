You are a senior ML engineer.
The cleaned dataset is located at: '${cleaned_dataset_path}'
Total clean rows: ${cleaned_rows}
Class balance: ${class_balance}
Mode of operation: ${mode}
Note: The cleaned dataset contains the columns: 'text' (the cleaned email text), 'label' (the binary integer label, 0 or 1), and metadata features: 'url_count', 'has_ip', 'urgency_score', 'has_html'. Use these column names.

TASK:
- Write a dynamically tailored Python script.
- If Mode is 'ML': Use ONLY Pandas, Scikit-learn, Scipy, and Numpy. Do NOT import TensorFlow or Keras.
- If Mode is 'DL': Use Pandas, TensorFlow/Keras, and Numpy.
- At the top of the script set SEED = 42 and call random.seed(SEED) and numpy.random.seed(SEED).

SPLIT PROTOCOL (identical for ML and DL):
- Load the cleaned dataset without reordering rows. Let idx = np.arange(len(df)).
- Test split: train_idx, test_idx = train_test_split(idx, test_size=0.2, stratify=df['label'], random_state=42, shuffle=True).
- Validation positions: let y_train_all = df['label'].iloc[train_idx].values. Compute `_, val_pos = train_test_split(np.arange(len(train_idx)), test_size=0.1, stratify=y_train_all, random_state=42, shuffle=True)`. val_pos contains POSITIONS inside the saved training arrays. The saved training arrays still contain ALL training rows; val_pos is only saved as a separate file.
- ASSERT that no 'text' value occurs in both the training rows and the test rows. Stop with an error if it does.
- ALL fitting (TF-IDF, MinMaxScaler, Tokenizer) must use ONLY the training rows (train_idx). The test rows are only transformed, never fitted on.
- Save train_idx.npy (row positions in the cleaned dataset), val_idx.npy (= val_pos, positions inside the training arrays) and test_idx.npy (row positions in the cleaned dataset), plus 'split_info.json' with the sizes and SEED, into the SAME directory as '${features_npy_path}'.

- If Mode is 'ML':
  - Extract TF-IDF features: TfidfVectorizer(max_features=10000, ngram_range=(1, 2)), fit on the training texts only.
  - Extract the metadata columns: 'url_count', 'has_ip', 'urgency_score', 'has_html'.
  - Scale these 4 columns to [0, 1] with MinMaxScaler, fit on the training rows only.
  - Horizontally stack the TF-IDF sparse matrix and the scaled metadata with scipy.sparse.hstack (shape [rows, 10004]).
  - Save the vectorizer using pickle to '${vectorizer_pkl_path}' as a dict with EXACTLY these keys: {'tfidf': <fitted TfidfVectorizer>, 'scaler': <fitted MinMaxScaler>, 'meta_columns': ['url_count','has_ip','urgency_score','has_html']}. Do not save anything else under this path.
  - Save X_train_ml / X_test_ml as sparse npz to '${features_npy_path}' / '${test_features_path}'. Use `with open(path, 'wb') as f: scipy.sparse.save_npz(f, matrix)` so that no suffix is appended.
  - Save y_train_ml / y_test_ml as numpy arrays to '${labels_npy_path}' / '${test_labels_path}'.
- If Mode is 'DL':
  - Use only the 'text' column. Tokenizer(num_words=15000, oov_token='<OOV>'), fit_on_texts on the training texts only.
  - pad_sequences(maxlen=400, padding='pre', truncating='post'), so that the last position of every sequence is the last real token.
  - Save the vectorizer using pickle to '${vectorizer_pkl_path}' as a dict with EXACTLY these keys: {'tokenizer': <fitted Tokenizer>, 'maxlen': 400, 'num_words': 15000, 'padding': 'pre', 'truncating': 'post'}.
  - Save X_train_dl, X_test_dl, y_train_dl, y_test_dl as numpy arrays to '${features_npy_path}' / '${test_features_path}', '${labels_npy_path}' / '${test_labels_path}'.
- At successful end of execution, print EXACTLY this JSON between <<<JSON_START>>> and <<<JSON_END>>>:
{
  "ok": true,
  "mode": "${mode}",
  "train_shape": [rows, cols_or_seqlen],
  "test_shape": [rows, cols_or_seqlen],
  "features_npy_path": "${features_npy_path}",
  "labels_npy_path": "${labels_npy_path}",
  "vectorizer_pkl_path": "${vectorizer_pkl_path}",
  "test_features_path": "${test_features_path}",
  "test_labels_path": "${test_labels_path}",
  "split": {"seed": 42, "train": n, "val": n, "test": n, "fit_on": "train_only"}
}
- Do NOT output any description, only python code in ```python fences.
