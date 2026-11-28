import os
import re
import json
import pandas as pd


def main():
    raw_dataset_path = 'data/D1_phishing_email.csv'
    output_dir = 'C:/TU/deu/tez_v3/thesis_pipeline/ML/runs/run_D1_ML_2026-11-28_18-42-28'
    cleaned_csv_path = os.path.join(output_dir, 'cleaned_dataset.csv')
    report_json_path = os.path.join(output_dir, 'cleaning_report.json')

    try:
        os.makedirs(output_dir, exist_ok=True)

        # Load raw dataset
        df_raw = pd.read_csv(raw_dataset_path)
        original_shape = list(df_raw.shape)
        raw_rows = original_shape[0]

        # Identify text and label columns
        columns = list(df_raw.columns)
        text_col = None
        label_col = None

        for col in columns:
            col_lower = str(col).lower()
            if 'text' in col_lower or 'email text' in col_lower or 'body' in col_lower:
                if text_col is None:
                    text_col = col
            if 'type' in col_lower or 'label' in col_lower or 'target' in col_lower:
                if label_col is None:
                    label_col = col

        if text_col is None:
            text_col = 'Email Text'
        if label_col is None:
            label_col = 'Email Type'

        # Label mapping helper
        def map_label_value(val):
            if pd.isna(val):
                return None
            val_str = str(val).strip().lower()
            if 'phish' in val_str or 'spam' in val_str or val_str in ['1', '1.0', 'true']:
                return 1
            if 'safe' in val_str or 'ham' in val_str or val_str in ['0', '0.0', 'false']:
                return 0
            return None

        # Filter unmappable rows
        valid_text_mask = df_raw[text_col].notna()
        mapped_labels = df_raw[label_col].apply(map_label_value)
        valid_label_mask = mapped_labels.notna()

        valid_mask = valid_text_mask & valid_label_mask
        removed_unmappable = int((~valid_mask).sum())

        df = df_raw[valid_mask].copy()
        df['label'] = mapped_labels[valid_mask].astype(int)

        # Regex definitions for metadata features
        url_regex = r'https?://\S+|www\.\S+|\b[a-zA-Z0-9.-]+\.(?:com|org|net)\b'
        ip_regex = r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b'
        urgency_keywords = [
            'verify', 'suspend', 'update', 'password', 'urgent',
            'immediate', 'security', 'warning', 'action required', 'alert'
        ]
        html_regex = r'<\s*/?\s*(html|head|body|div|span|table|tr|td|th|img|a|p|br|font|center|style|script|meta|link|ul|ol|li|h[1-6])\b[^>]*>'
        href_regex = r'\bhref\s*='

        # Extraction functions operating directly on raw text BEFORE normalization/filtering
        def count_urls(raw_text):
            t_str = str(raw_text) if pd.notna(raw_text) else ""
            return len(re.findall(url_regex, t_str, flags=re.IGNORECASE))

        def check_has_ip(raw_text):
            t_str = str(raw_text) if pd.notna(raw_text) else ""
            return 1 if re.search(ip_regex, t_str) else 0

        def calc_urgency_score(raw_text):
            t_str = str(raw_text).lower() if pd.notna(raw_text) else ""
            return sum(t_str.count(kw) for kw in urgency_keywords)

        def check_has_html(raw_text):
            t_str = str(raw_text) if pd.notna(raw_text) else ""
            if re.search(html_regex, t_str, flags=re.IGNORECASE) or re.search(href_regex, t_str, flags=re.IGNORECASE):
                return 1
            return 0

        df['url_count'] = df[text_col].apply(count_urls)
        df['has_ip'] = df[text_col].apply(check_has_ip)
        df['urgency_score'] = df[text_col].apply(calc_urgency_score)
        df['has_html'] = df[text_col].apply(check_has_html)

        # REPRODUCIBLE CLEANING PROTOCOL
        # Step 1: Create 'text' column from raw text: lowercase, replace whitespace runs with ONE space, strip
        def clean_whitespace(raw_text):
            t_str = str(raw_text).lower()
            return re.sub(r'\s+', ' ', t_str).strip()

        df['text'] = df[text_col].apply(clean_whitespace)

        # Step 2: Remove rows where 'text' is empty OR is exactly 'empty'
        empty_mask = (df['text'] == '') | (df['text'] == 'empty')
        removed_empty = int(empty_mask.sum())
        df = df[~empty_mask].copy()

        # Step 3: Remove all rows whose 'text' appears with BOTH labels
        label_counts_per_text = df.groupby('text')['label'].nunique()
        conflicting_texts = set(label_counts_per_text[label_counts_per_text > 1].index)
        conflicting_mask = df['text'].isin(conflicting_texts)
        removed_conflicting = int(conflicting_mask.sum())
        df = df[~conflicting_mask].copy()

        # Step 4: Remove exact duplicates of 'text', keeping the FIRST occurrence
        dup_mask = df.duplicated(subset=['text'], keep='first')
        removed_duplicates = int(dup_mask.sum())
        df = df[~dup_mask].copy()

        # Step 5: Reset index
        df = df.reset_index(drop=True)

        # Ensure correct column ordering and selection
        final_cols = ['text', 'label', 'url_count', 'has_ip', 'urgency_score', 'has_html']
        df_cleaned = df[final_cols]
        cleaned_shape = list(df_cleaned.shape)
        cleaned_rows = cleaned_shape[0]

        # Calculate class balance
        balance = df_cleaned['label'].value_counts().to_dict()
        class_balance = {
            "0": int(balance.get(0, 0)),
            "1": int(balance.get(1, 0))
        }

        # Save cleaned dataset
        df_cleaned.to_csv(cleaned_csv_path, index=False)

        # Write cleaning report JSON
        report_content = {
            "raw_rows": raw_rows,
            "removed_unmappable": removed_unmappable,
            "removed_empty": removed_empty,
            "removed_conflicting": removed_conflicting,
            "removed_duplicates": removed_duplicates,
            "cleaned_rows": cleaned_rows,
            "class_balance": class_balance,
            "regexes_and_keywords": {
                "url_regex": url_regex,
                "ip_regex": ip_regex,
                "urgency_keywords": urgency_keywords,
                "html_regex": html_regex,
                "href_regex": href_regex
            }
        }
        with open(report_json_path, 'w', encoding='utf-8') as f:
            json.dump(report_content, f, indent=2)

        # Print structured JSON output
        result_output = {
            "ok": True,
            "original_shape": original_shape,
            "cleaned_shape": cleaned_shape,
            "cleaned_dataset_path": cleaned_csv_path,
            "class_balance": class_balance,
            "removed": {
                "unmappable": removed_unmappable,
                "empty": removed_empty,
                "conflicting": removed_conflicting,
                "duplicates": removed_duplicates
            }
        }

        print("<<<JSON_START>>>")
        print(json.dumps(result_output, indent=2))
        print("<<<JSON_END>>>")

    except Exception as e:
        error_output = {
            "ok": False,
            "error": str(e)
        }
        print("<<<JSON_START>>>")
        print(json.dumps(error_output, indent=2))
        print("<<<JSON_END>>>")


if __name__ == '__main__':
    main()
