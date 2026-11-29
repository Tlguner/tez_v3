import os
import re
import json
import pandas as pd

def main():
    raw_dataset_path = 'data/D2_phishing_email.csv'
    output_path = 'C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D2_ML_2026-11-29_02-38-30/cleaned_dataset.csv'
    report_path = 'C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D2_ML_2026-11-29_02-38-30/cleaning_report.json'
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    try:
        # Load dataset
        df = pd.read_csv(raw_dataset_path)
        original_shape = list(df.shape)
        raw_rows = len(df)
        
        # Identify text and label columns dynamically
        text_col = None
        label_col = None
        
        for col in df.columns:
            c_lower = str(col).lower().strip()
            if c_lower in ['text_combined', 'text', 'email', 'body', 'content', 'message', 'mail']:
                text_col = col
            elif c_lower in ['label', 'target', 'class', 'spam', 'phishing']:
                label_col = col

        if text_col is None:
            obj_cols = df.select_dtypes(include=['object', 'string']).columns
            if len(obj_cols) > 0:
                text_col = max(obj_cols, key=lambda c: df[c].astype(str).str.len().mean())
            else:
                text_col = df.columns[0]
                
        if label_col is None:
            cols_left = [c for c in df.columns if c != text_col]
            if len(cols_left) > 0:
                label_col = min(cols_left, key=lambda c: df[c].nunique())
            else:
                label_col = df.columns[-1]

        # Map labels helper
        def map_label(val):
            if pd.isna(val):
                return None
            val_str = str(val).strip().lower()
            if val_str in ['1', '1.0', 'phishing', 'spam', 'bad', 'malicious', 'phish']:
                return 1
            elif val_str in ['0', '0.0', 'safe', 'ham', 'good', 'legitimate', 'normal', 'benign']:
                return 0
            try:
                val_num = float(val_str)
                if val_num == 1.0:
                    return 1
                elif val_num == 0.0:
                    return 0
            except ValueError:
                pass
            return None

        # Handle unmappable rows (NaN text, NaN label, or unmappable label values)
        raw_text_series = df[text_col]
        mapped_labels = df[label_col].apply(map_label)
        
        unmappable_mask = raw_text_series.isna() | mapped_labels.isna()
        removed_unmappable = int(unmappable_mask.sum())
        
        df = df[~unmappable_mask].copy()
        df['label'] = mapped_labels[~unmappable_mask].astype(int)

        # Extraction of metadata features from RAW text BEFORE normalization/filtering
        raw_texts = df[text_col].astype(str)

        url_regex_str = r'https?://\S+|www\.\S+|\b[a-zA-Z0-9_.-]+\.(?:com|org|net)\b'
        ip_regex_str = r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b'
        urgency_keywords = ['verify', 'suspend', 'update', 'password', 'urgent', 'immediate', 'security', 'warning', 'action required', 'alert']
        urgency_regex_str = r'\b(?:' + '|'.join([re.escape(k) for k in urgency_keywords]) + r')\b'
        html_tag_regex_str = r'<\s*/?\s*(html|head|body|div|span|table|tr|td|th|img|a|p|br|font|center|style|script|meta|link|ul|ol|li|h[1-6])\b[^>]*>'
        href_regex_str = r'\bhref\s*='

        url_pattern = re.compile(url_regex_str, re.IGNORECASE)
        ip_pattern = re.compile(ip_regex_str)
        urgency_pattern = re.compile(urgency_regex_str, re.IGNORECASE)
        html_tag_pattern = re.compile(html_tag_regex_str, re.IGNORECASE)
        href_pattern = re.compile(href_regex_str, re.IGNORECASE)

        df['url_count'] = raw_texts.apply(lambda t: len(url_pattern.findall(t)))
        df['has_ip'] = raw_texts.apply(lambda t: 1 if ip_pattern.search(t) else 0)
        df['urgency_score'] = raw_texts.apply(lambda t: len(urgency_pattern.findall(t)))
        df['has_html'] = raw_texts.apply(lambda t: 1 if (html_tag_pattern.search(t) or href_pattern.search(t)) else 0)

        # CLEANING PROTOCOL
        # 1. Lowercase, replace runs of whitespace with one space, strip leading/trailing spaces
        df['text'] = raw_texts.str.lower().str.replace(r'\s+', ' ', regex=True).str.strip()

        # 2. Remove rows where 'text' is empty or is exactly 'empty'
        empty_mask = (df['text'] == '') | (df['text'] == 'empty')
        removed_empty = int(empty_mask.sum())
        df = df[~empty_mask].copy()

        # 3. Find every 'text' value that appears with BOTH labels. Remove ALL rows of those texts.
        label_counts = df.groupby('text')['label'].nunique()
        conflicting_texts = set(label_counts[label_counts > 1].index)
        conflicting_mask = df['text'].isin(conflicting_texts)
        removed_conflicting = int(conflicting_mask.sum())
        df = df[~conflicting_mask].copy()

        # 4. Remove exact duplicates of 'text', keeping FIRST occurrence
        len_before_dup = len(df)
        df = df.drop_duplicates(subset=['text'], keep='first')
        removed_duplicates = int(len_before_dup - len(df))

        # 5. Reset index
        df = df.reset_index(drop=True)

        # Select target columns
        final_cols = ['text', 'label', 'url_count', 'has_ip', 'urgency_score', 'has_html']
        df = df[final_cols]

        # Save cleaned dataset
        df.to_csv(output_path, index=False)

        # Class balance calculation
        counts = df['label'].value_counts()
        class_balance = {
            "0": int(counts.get(0, 0)),
            "1": int(counts.get(1, 0))
        }

        cleaning_report = {
            "raw_rows": raw_rows,
            "removed_unmappable": removed_unmappable,
            "removed_empty": removed_empty,
            "removed_conflicting": removed_conflicting,
            "removed_duplicates": removed_duplicates,
            "cleaned_rows": len(df),
            "class_balance": class_balance,
            "regexes_and_keywords": {
                "url_regex": url_regex_str,
                "ip_regex": ip_regex_str,
                "urgency_keywords": urgency_keywords,
                "html_tag_regex": html_tag_regex_str,
                "href_regex": href_regex_str
            }
        }

        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(cleaning_report, f, indent=2)

        result = {
            "ok": True,
            "original_shape": original_shape,
            "cleaned_shape": [len(df), len(final_cols)],
            "cleaned_dataset_path": output_path,
            "class_balance": class_balance,
            "removed": {
                "unmappable": removed_unmappable,
                "empty": removed_empty,
                "conflicting": removed_conflicting,
                "duplicates": removed_duplicates
            }
        }

        print("<<<JSON_START>>>")
        print(json.dumps(result, indent=2))
        print("<<<JSON_END>>>")

    except Exception as e:
        err_result = {
            "ok": False,
            "error": str(e)
        }
        print("<<<JSON_START>>>")
        print(json.dumps(err_result, indent=2))
        print("<<<JSON_END>>>")

if __name__ == '__main__':
    main()
