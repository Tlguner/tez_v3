You are a senior data engineer.
The raw dataset is located at: '${dataset_path}'
Analyze the following dataset metadata:
Total rows: ${total_rows}
EDA Summary: ${eda_summary}

TASK:
- You MUST load and clean the ENTIRE actual dataset. DO NOT generate any fake, miniature, sampled, or artificial datasets in the script.
- Automatically identify the text column (email content) and the label column (phishing vs. safe).
- Write a dynamically tailored Python script that cleans the dataset.
- Ignore all other columns in the dataset, but extract 4 metadata features directly from the RAW text column BEFORE any normalization or filtering:
  - 'url_count': Total count of URLs/links (matching 'http', 'https', 'www', or domain extensions like '.com', '.org', '.net') in the raw text.
  - 'has_ip': 1 if the raw text matches this Python raw string regex: r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b', otherwise 0.
  - 'urgency_score': Total frequency count (case-insensitive) of these keywords: 'verify', 'suspend', 'update', 'password', 'urgent', 'immediate', 'security', 'warning', 'action required', 'alert'. Compute it EXACTLY as `sum(raw_text.lower().count(kw) for kw in keywords)`: a plain substring count on the lower-cased raw text (so 'updated' counts for 'update'). Do NOT use word-boundary regexes (`\b`) or token matching; the score must be identical across independent runs.
  - 'has_html': 1 if the raw text matches (case-insensitive) the regex r'<\s*/?\s*(html|head|body|div|span|table|tr|td|th|img|a|p|br|font|center|style|script|meta|link|ul|ol|li|h[1-6])\b[^>]*>' OR the regex r'\bhref\s*=', otherwise 0. Do NOT use plain substring checks such as 'div' in text.
- Map the label column to binary integers (1 for phishing/spam variants, 0 for safe/ham variants).
- **TYPE SAFETY RULE**: Before any string operation, cast values with `.astype(str)` or handle NaN, to prevent `TypeError: 'in <string>' requires string as left operand`.
- Drop unmappable rows (NaN text, NaN label, or label values that cannot be mapped). Count them as removed_unmappable.

REPRODUCIBLE CLEANING PROTOCOL (apply in EXACTLY this order, on the ENTIRE dataset; never shuffle, sample, or reorder rows):
1. Create the 'text' column from the raw text: lowercase, replace every run of whitespace (spaces, tabs, newlines) with ONE space, strip leading and trailing spaces. Do NOT remove stopwords, punctuation, digits, URLs, or HTML tags. Do NOT stem or lemmatize.
2. Remove rows whose 'text' is empty OR is exactly the placeholder word 'empty' (after step 1; the source files contain content-less rows whose body is just the word 'empty'). Count all of them as removed_empty.
3. Find every 'text' value that appears with BOTH labels. Remove ALL rows of those texts. Count the removed rows as removed_conflicting.
4. Remove exact duplicates of 'text', keeping the FIRST occurrence. Count removed rows as removed_duplicates.
5. Reset the index (drop=True).

- Save the clean DataFrame (columns: 'text', 'label', 'url_count', 'has_ip', 'urgency_score', 'has_html') strictly to: '${cleaned_dataset_path}'
- Also write a file named 'cleaning_report.json' in the SAME directory as '${cleaned_dataset_path}', containing: raw_rows, removed_unmappable, removed_empty, removed_conflicting, removed_duplicates, cleaned_rows, class_balance, and the exact regexes/keyword list used.
- Write a try-except block.
- At the very end of successful execution, output EXACTLY this JSON format between <<<JSON_START>>> and <<<JSON_END>>>:
{
  "ok": true,
  "original_shape": [rows, cols],
  "cleaned_shape": [rows, 6],
  "cleaned_dataset_path": "${cleaned_dataset_path}",
  "class_balance": {"0": count0, "1": count1},
  "removed": {"unmappable": n, "empty": n, "conflicting": n, "duplicates": n}
}
- Do NOT write markdown fences other than ```python. Output only python code.
