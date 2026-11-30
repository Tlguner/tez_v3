import os
import re
import json
import pandas as pd

def main():
    raw_path = 'data/D2_phishing_email.csv'
    output_path = 'C:/TU/deu/tez_v3/thesis_pipeline/DL/runs/run_D2_DL_2026-11-30_13-19-15/cleaned_dataset.csv'
    report_path = os.path.join(os.path.dirname(output_path), 'cleaning_report.json')

    try:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        df_raw = pd.read_csv(raw_path)
        raw_rows, raw_cols = df_raw.shape

        # Identify text and label columns
        text_col = 'text_combined' if 'text_combined' in df_raw.columns else df_raw.columns[0]
        label_col = 'label' if 'label' in df_raw.columns else df_raw.columns[1]

        # Map labels safely
        def map_label(val):
            if pd.isna(val):
                return None
            s = str(val).strip().lower()
            if s in ['1', '1.0', 'phishing', 'spam', 'malicious', 'bad']:
                return 1
            elif s in ['0', '0.0', 'safe', 'ham', 'legitimate', 'good']:
                return 0
            try:
                num = float(s)
                if num == 1.0:
                    return 1
                if num == 0.0:
                    return 0
            except ValueError:
                pass
            return None

        mapped_labels = df_raw[label_col].apply(map_label)
        unmappable_mask = df_raw[text_col].isna() | df_raw[label_col].isna() | mapped_labels.isna()
        removed_unmappable = int(unmappable_mask.sum())

        df = df_raw[~unmappable_mask].copy()
        df['label'] = mapped_labels[~unmappable_mask].astype(int)

        # Extraction of metadata features from RAW text BEFORE cleaning/normalization
        keywords = ['verify', 'suspend', 'update', 'password', 'urgent', 'immediate', 'security', 'warning', 'action required', 'alert']
        url_regex = re.compile(r'https?://\S+|www\.\S+|\b\S+?\.(?:com|org|net)\b', re.IGNORECASE)
        ip_regex = re.compile(r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b')
        html_regex1 = re.compile(r'<\s*/?\s*(html|head|body|div|span|table|tr|td|th|img|a|p|br|font|center|style|script|meta|link|ul|ol|li|h[1-6])\b[^>]*>', re.IGNORECASE)
        html_regex2 = re.compile(r'\bhref\s*=', re.IGNORECASE)

        url_counts = []
        has_ips = []
        urgency_scores = []
        has_htmls = []

        for val in df[text_col]:
            raw_text = str(val)
            url_counts.append(len(url_regex.findall(raw_text)))
            has_ips.append(1 if ip_regex.search(raw_text) else 0)
            
            raw_lower = raw_text.lower()
            urgency_scores.append(sum(raw_lower.count(kw) for kw in keywords))
            
            is_html = 1 if (html_regex1.search(raw_text) or html_regex2.search(raw_text)) else 0
            has_htmls.append(is_html)

        df['url_count'] = url_counts
        df['has_ip'] = has_ips
        df['urgency_score'] = urgency_scores
        df['has_html'] = has_htmls

        # REPRODUCIBLE CLEANING PROTOCOL
        # 1. Create 'text' column: lowercase, replace whitespace runs with one space, strip spaces
        df['text'] = df[text_col].astype(str).apply(lambda x: re.sub(r'\s+', ' ', x.lower()).strip())

        # 2. Remove empty text or exactly placeholder word 'empty'
        empty_mask = (df['text'] == '') | (df['text'] == 'empty')
        removed_empty = int(empty_mask.sum())
        df = df[~empty_mask].copy()

        # 3. Find every 'text' value appearing with BOTH labels and remove ALL rows
        label_counts_per_text = df.groupby('text')['label'].nunique()
        conflicting_texts = set(label_counts_per_text[label_counts_per_text > 1].index)
        conflicting_mask = df['text'].isin(conflicting_texts)
        removed_conflicting = int(conflicting_mask.sum())
        df = df[~conflicting_mask].copy()

        # 4. Remove exact duplicates of 'text', keeping FIRST occurrence
        dup_mask = df.duplicated(subset=['text'], keep='first')
        removed_duplicates = int(dup_mask.sum())
        df = df[~dup_mask].copy()

        # 5. Reset index
        df = df.reset_index(drop=True)

        # Keep columns in exact order
        output_cols = ['text', 'label', 'url_count', 'has_ip', 'urgency_score', 'has_html']
        df = df[output_cols]

        # Save cleaned dataset
        df.to_csv(output_path, index=False)

        class_balance = {
            "0": int((df['label'] == 0).sum()),
            "1": int((df['label'] == 1).sum())
        }

        # Save cleaning report
        report_data = {
            "raw_rows": raw_rows,
            "removed_unmappable": removed_unmappable,
            "removed_empty": removed_empty,
            "removed_conflicting": removed_conflicting,
            "removed_duplicates": removed_duplicates,
            "cleaned_rows": len(df),
            "class_balance": class_balance,
            "keywords": keywords,
            "regexes": {
                "url_regex": r'https?://\S+|www\.\S+|\b\S+?\.(?:com|org|net)\b',
                "ip_regex": r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b',
                "html_regex1": r'<\s*/?\s*(html|head|body|div|span|table|tr|td|th|img|a|p|br|font|center|style|script|meta|link|ul|ol|li|h[1-6])\b[^>]*>',
                "html_regex2": r'\bhref\s*='
            }
        }

        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, indent=2)

        output_json = {
            "ok": True,
            "original_shape": [raw_rows, raw_cols],
            "cleaned_shape": [len(df), 6],
            "cleaned_dataset_path": output_path.replace("\\", "/"),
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
        error_json = {
            "ok": False,
            "error": str(e)
        }
        print("<<<JSON_START>>>")
        print(json.dumps(error_json, indent=2))
        print("<<<JSON_END>>>")

if __name__ == '__main__':
    main()
