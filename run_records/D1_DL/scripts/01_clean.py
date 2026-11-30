import os
import re
import json
import pandas as pd

def main():
    raw_path = 'data/D1_phishing_email.csv'
    out_dir = 'C:/TU/deu/tez_v3/thesis_pipeline/DL/runs/run_D1_DL_2026-11-29_20-11-28'
    cleaned_path = os.path.join(out_dir, 'cleaned_dataset.csv')
    report_path = os.path.join(out_dir, 'cleaning_report.json')

    os.makedirs(out_dir, exist_ok=True)

    try:
        # Load raw dataset
        df_raw = pd.read_csv(raw_path)
        original_shape = list(df_raw.shape)
        raw_rows = original_shape[0]

        # Automatically identify text and label columns
        text_col = None
        label_col = None

        for col in df_raw.columns:
            col_lower = str(col).lower()
            if 'text' in col_lower or 'email' in col_lower or 'body' in col_lower or 'content' in col_lower:
                if text_col is None and 'type' not in col_lower and 'label' not in col_lower and 'target' not in col_lower:
                    text_col = col
            if 'type' in col_lower or 'label' in col_lower or 'target' in col_lower or 'class' in col_lower:
                if label_col is None:
                    label_col = col

        # Fallback column detection if not found by keywords
        if text_col is None:
            text_col = 'Email Text' if 'Email Text' in df_raw.columns else df_raw.columns[1]
        if label_col is None:
            label_col = 'Email Type' if 'Email Type' in df_raw.columns else df_raw.columns[2]

        df = df_raw.copy()

        # Compile Feature Extraction Regexes
        url_pattern = re.compile(r'https?://\S+|www\.\S+|\b[a-zA-Z0-9.-]+\.(?:com|org|net)\b', re.IGNORECASE)
        ip_pattern = re.compile(r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b')
        urgency_kw_list = ['verify', 'suspend', 'update', 'password', 'urgent', 'immediate', 'security', 'warning', 'action required', 'alert']
        urgency_pattern = re.compile(r'\b(?:' + '|'.join(re.escape(k) for k in urgency_kw_list) + r')\b', re.IGNORECASE)
        html_pattern = re.compile(
            r'<\s*/?\s*(html|head|body|div|span|table|tr|td|th|img|a|p|br|font|center|style|script|meta|link|ul|ol|li|h[1-6])\b[^>]*>|\bhref\s*=',
            re.IGNORECASE
        )

        # Type Safety: Handle NaN and convert raw text to string BEFORE feature extraction
        raw_text_series = df[text_col].fillna('').astype(str)

        # Extract 4 metadata features directly from RAW text
        df['url_count'] = raw_text_series.apply(lambda t: len(url_pattern.findall(t)))
        df['has_ip'] = raw_text_series.apply(lambda t: 1 if ip_pattern.search(t) else 0)
        df['urgency_score'] = raw_text_series.apply(lambda t: len(urgency_pattern.findall(t)))
        df['has_html'] = raw_text_series.apply(lambda t: 1 if html_pattern.search(t) else 0)

        # Map labels
        def map_label(val):
            if pd.isna(val):
                return None
            val_str = str(val).strip().lower()
            if 'phish' in val_str or 'spam' in val_str or val_str == '1':
                return 1
            elif 'safe' in val_str or 'ham' in val_str or val_str == '0':
                return 0
            return None

        df['label'] = df[label_col].apply(map_label)

        # Drop unmappable rows (NaN in raw text col, NaN in label col, or unmapped label)
        unmappable_mask = df[text_col].isna() | df['label'].isna()
        removed_unmappable = int(unmappable_mask.sum())
        df = df[~unmappable_mask].copy()
        df['label'] = df['label'].astype(int)

        # PROTOCOL STEP 1: Create 'text' column from raw text (lowercase, replace whitespace, strip)
        df['text'] = df[text_col].astype(str).str.lower().str.replace(r'\s+', ' ', regex=True).str.strip()

        # PROTOCOL STEP 2: Remove empty rows or rows with text == 'empty'
        empty_mask = (df['text'] == '') | (df['text'] == 'empty')
        removed_empty = int(empty_mask.sum())
        df = df[~empty_mask].copy()

        # PROTOCOL STEP 3: Remove texts appearing with BOTH labels (conflicting)
        conflicting_texts = df.groupby('text')['label'].nunique()
        conflicting_set = set(conflicting_texts[conflicting_texts > 1].index)
        conflicting_mask = df['text'].isin(conflicting_set)
        removed_conflicting = int(conflicting_mask.sum())
        df = df[~conflicting_mask].copy()

        # PROTOCOL STEP 4: Remove exact duplicates of 'text', keeping FIRST occurrence
        dup_mask = df.duplicated(subset=['text'], keep='first')
        removed_duplicates = int(dup_mask.sum())
        df = df[~dup_mask].copy()

        # PROTOCOL STEP 5: Reset index
        df = df.reset_index(drop=True)

        # Select final columns in required order
        final_cols = ['text', 'label', 'url_count', 'has_ip', 'urgency_score', 'has_html']
        df_cleaned = df[final_cols]

        # Save cleaned dataset
        df_cleaned.to_csv(cleaned_path, index=False)

        # Calculate class balance
        cb_counts = df_cleaned['label'].value_counts().to_dict()
        class_balance = {str(k): int(v) for k, v in cb_counts.items()}

        cleaned_shape = list(df_cleaned.shape)

        # Save cleaning report JSON
        report_data = {
            "raw_rows": raw_rows,
            "removed_unmappable": removed_unmappable,
            "removed_empty": removed_empty,
            "removed_conflicting": removed_conflicting,
            "removed_duplicates": removed_duplicates,
            "cleaned_rows": cleaned_shape[0],
            "class_balance": class_balance,
            "regexes_used": {
                "url_regex": url_pattern.pattern,
                "has_ip_regex": ip_pattern.pattern,
                "urgency_keywords": urgency_kw_list,
                "has_html_regex": html_pattern.pattern
            }
        }

        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, indent=2)

        output_json = {
            "ok": True,
            "original_shape": original_shape,
            "cleaned_shape": cleaned_shape,
            "cleaned_dataset_path": cleaned_path,
            "class_balance": class_balance,
            "removed": {
                "unmappable": removed_unmappable,
                "empty": removed_empty,
                "conflicting": removed_conflicting,
                "duplicates": removed_duplicates
            }
        }

        print("<<<JSON_START>>>")
        print(json.dumps(output_json, indent=2))
        print("<<<JSON_END>>>")

    except Exception as e:
        err_json = {
            "ok": False,
            "error": str(e)
        }
        print("<<<JSON_START>>>")
        print(json.dumps(err_json, indent=2))
        print("<<<JSON_END>>>")

if __name__ == '__main__':
    main()
