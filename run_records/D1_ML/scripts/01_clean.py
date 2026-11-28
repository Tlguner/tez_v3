import os
import re
import json
import pandas as pd
import numpy as np

def main():
    raw_csv_path = 'data/D1_phishing_email.csv'
    output_csv_path = 'C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_00-59-52/cleaned_dataset.csv'
    report_json_path = 'C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_00-59-52/cleaning_report.json'

    try:
        os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
        
        # Load raw dataset
        df_raw = pd.read_csv(raw_csv_path)
        original_shape = list(df_raw.shape)
        raw_rows = len(df_raw)

        # Automatically identify text and label columns
        text_col = None
        label_col = None
        
        for col in df_raw.columns:
            col_lower = str(col).lower().strip()
            if col_lower in ['email text', 'text', 'email_text', 'body', 'content', 'mail']:
                text_col = col
            elif col_lower in ['email type', 'label', 'email_type', 'type', 'target', 'class']:
                label_col = col
                
        if text_col is None:
            obj_cols = df_raw.select_dtypes(include=['object', 'string']).columns
            if len(obj_cols) > 0:
                text_col = max(obj_cols, key=lambda c: df_raw[c].astype(str).str.len().mean())
            else:
                text_col = df_raw.columns[1]

        if label_col is None:
            candidate_cols = [c for c in df_raw.columns if c != text_col]
            for c in candidate_cols:
                if df_raw[c].nunique() <= 20:
                    label_col = c
                    break
            if label_col is None:
                label_col = candidate_cols[-1]

        # Metadata extraction regex patterns and keywords
        url_regex_str = r'https?://\S+|www\.\S+|\b[a-zA-Z0-9._%+-]+\.(?:com|org|net|edu|gov|io|co|info|biz)\b'
        ip_regex_str = r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b'
        urgency_keywords = ['verify', 'suspend', 'update', 'password', 'urgent', 'immediate', 'security', 'warning', 'action required', 'alert']
        html_regex_str1 = r'<\s*/?\s*(html|head|body|div|span|table|tr|td|th|img|a|p|br|font|center|style|script|meta|link|ul|ol|li|h[1-6])\b[^>]*>'
        html_regex_str2 = r'\bhref\s*='

        url_pattern = re.compile(url_regex_str, re.IGNORECASE)
        ip_pattern = re.compile(ip_regex_str)
        html_pattern1 = re.compile(html_regex_str1, re.IGNORECASE)
        html_pattern2 = re.compile(html_regex_str2, re.IGNORECASE)

        # Extract metadata features BEFORE normalization or filtering
        url_counts = []
        has_ips = []
        urgency_scores = []
        has_htmls = []

        for val in df_raw[text_col]:
            if pd.isna(val) or val is None:
                raw_text = ""
            else:
                raw_text = str(val)

            # url_count
            urls = url_pattern.findall(raw_text)
            url_counts.append(len(urls))

            # has_ip
            has_ips.append(1 if ip_pattern.search(raw_text) else 0)

            # urgency_score
            raw_text_lower = raw_text.lower()
            u_score = sum(raw_text_lower.count(kw) for kw in urgency_keywords)
            urgency_scores.append(u_score)

            # has_html
            if html_pattern1.search(raw_text) or html_pattern2.search(raw_text):
                has_htmls.append(1)
            else:
                has_htmls.append(0)

        df = df_raw.copy()
        df['url_count'] = url_counts
        df['has_ip'] = has_ips
        df['urgency_score'] = urgency_scores
        df['has_html'] = has_htmls

        # Map labels
        def map_label_val(val):
            if pd.isna(val) or val is None:
                return np.nan
            s = str(val).strip().lower()
            if 'phish' in s or 'spam' in s or s == '1':
                return 1
            elif 'safe' in s or 'ham' in s or s == '0':
                return 0
            return np.nan

        df['label'] = df[label_col].apply(map_label_val)

        # Drop unmappable rows (NaN text, NaN label, or label values that cannot be mapped)
        unmappable_mask = df[text_col].isna() | df['label'].isna()
        removed_unmappable = int(unmappable_mask.sum())
        df = df[~unmappable_mask].copy()
        df['label'] = df['label'].astype(int)

        # REPRODUCIBLE CLEANING PROTOCOL
        # 1. Create 'text' column from raw text: lowercase, replace whitespace runs with 1 space, strip
        df['text'] = df[text_col].astype(str).str.lower().str.replace(r'\s+', ' ', regex=True).str.strip()

        # 2. Remove rows whose 'text' is empty
        empty_mask = df['text'] == ''
        removed_empty = int(empty_mask.sum())
        df = df[~empty_mask].copy()

        # 3. Find every 'text' value appearing with BOTH labels. Remove ALL rows of those texts.
        text_label_counts = df.groupby('text')['label'].nunique()
        conflicting_texts = set(text_label_counts[text_label_counts > 1].index)
        conflicting_mask = df['text'].isin(conflicting_texts)
        removed_conflicting = int(conflicting_mask.sum())
        df = df[~conflicting_mask].copy()

        # 4. Remove exact duplicates of 'text', keeping FIRST occurrence
        dup_mask = df.duplicated(subset=['text'], keep='first')
        removed_duplicates = int(dup_mask.sum())
        df = df[~dup_mask].copy()

        # 5. Reset index
        df = df.reset_index(drop=True)

        # Select final columns in required order
        final_cols = ['text', 'label', 'url_count', 'has_ip', 'urgency_score', 'has_html']
        df_clean = df[final_cols]

        # Save cleaned dataset
        df_clean.to_csv(output_csv_path, index=False)

        # Class balance calculation
        class_counts = df_clean['label'].value_counts().to_dict()
        class_balance = {
            "0": int(class_counts.get(0, 0)),
            "1": int(class_counts.get(1, 0))
        }

        cleaned_rows = len(df_clean)

        # Save cleaning report JSON
        report_data = {
            "raw_rows": raw_rows,
            "removed_unmappable": removed_unmappable,
            "removed_empty": removed_empty,
            "removed_conflicting": removed_conflicting,
            "removed_duplicates": removed_duplicates,
            "cleaned_rows": cleaned_rows,
            "class_balance": class_balance,
            "regexes_and_keywords": {
                "url_regex": url_regex_str,
                "has_ip_regex": ip_regex_str,
                "urgency_keywords": urgency_keywords,
                "has_html_regex1": html_regex_str1,
                "has_html_regex2": html_regex_str2
            }
        }

        with open(report_json_path, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, indent=2)

        # Final console output
        result_json = {
            "ok": True,
            "original_shape": original_shape,
            "cleaned_shape": list(df_clean.shape),
            "cleaned_dataset_path": output_csv_path,
            "class_balance": class_balance,
            "removed": {
                "unmappable": removed_unmappable,
                "empty": removed_empty,
                "conflicting": removed_conflicting,
                "duplicates": removed_duplicates
            }
        }

        print("<<<JSON_START>>>")
        print(json.dumps(result_json, indent=2))
        print("<<<JSON_END>>>")

    except Exception as e:
        error_json = {
            "ok": False,
            "error": str(e)
        }
        print("<<<JSON_START>>>")
        print(json.dumps(error_json, indent=2))
        print("<<<JSON_END>>>")

if __name__ == '__main__':
    main()
