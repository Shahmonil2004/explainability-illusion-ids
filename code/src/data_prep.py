"""
data_prep.py
============
Loads NSL-KDD (from data/)
and isolates the "zero-day" subset of KDDTest+: rows whose attack label
never appears anywhere in KDDTrain+.

The zero-day label set is computed empirically as a set difference, not
hardcoded — NSL-KDD's exact "novel attack" list varies slightly by mirror/
version, and some attacks people commonly assume are novel (e.g. 'satan')
are actually present in KDDTrain+ in the standard distribution. Trusting
the file over a remembered list avoids silently mislabeling the subset.
"""
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).parent.parent
NSLKDD_DIR = REPO_ROOT / 'data'
OUT_DIR = REPO_ROOT / 'data'

COL_NAMES = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
    'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in',
    'num_compromised', 'root_shell', 'su_attempted', 'num_root',
    'num_file_creations', 'num_shells', 'num_access_files', 'num_outbound_cmds',
    'is_host_login', 'is_guest_login', 'count', 'srv_count', 'serror_rate',
    'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate', 'same_srv_rate',
    'diff_srv_rate', 'srv_diff_host_rate', 'dst_host_count',
    'dst_host_srv_count', 'dst_host_same_srv_rate', 'dst_host_diff_srv_rate',
    'dst_host_same_src_port_rate', 'dst_host_srv_diff_host_rate',
    'dst_host_serror_rate', 'dst_host_srv_serror_rate',
    'dst_host_rerror_rate', 'dst_host_srv_rerror_rate', 'label', 'difficulty'
]


def load_raw():
    train_path = NSLKDD_DIR / 'KDDTrain+.txt'
    test_path = NSLKDD_DIR / 'KDDTest+.txt'
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Expected NSL-KDD files at {NSLKDD_DIR} "
            f"— not found; see README.md.")

    train_df = pd.read_csv(train_path, names=COL_NAMES, header=None)
    test_df = pd.read_csv(test_path, names=COL_NAMES, header=None)
    train_df = train_df.drop(columns=['difficulty'], errors='ignore')
    test_df = test_df.drop(columns=['difficulty'], errors='ignore')
    train_df['label'] = train_df['label'].str.strip()
    test_df['label'] = test_df['label'].str.strip()
    return train_df, test_df


def isolate_zero_day(train_df, test_df):
    train_attack_types = set(train_df.loc[train_df['label'] != 'normal', 'label'].unique())
    test_attack_types = set(test_df.loc[test_df['label'] != 'normal', 'label'].unique())
    zero_day_types = sorted(test_attack_types - train_attack_types)

    print(f"Attack types in KDDTrain+: {len(train_attack_types)}")
    print(f"Attack types in KDDTest+:  {len(test_attack_types)}")
    print(f"Zero-day attack types (in test, absent from train): {len(zero_day_types)}")
    print(f"  {zero_day_types}")

    zero_day_df = test_df[test_df['label'].isin(zero_day_types)].reset_index(drop=True)
    print(f"Zero-day test rows: {len(zero_day_df)} / {len(test_df)} total test rows")
    print(zero_day_df['label'].value_counts())
    return zero_day_df, zero_day_types


def main():
    train_df, test_df = load_raw()
    zero_day_df, zero_day_types = isolate_zero_day(train_df, test_df)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / 'zero_day_test.csv'
    zero_day_df.to_csv(out_path, index=False)
    print(f"Saved: {out_path.resolve()}")

    # Also save the actual label list used, for traceability in the paper.
    labels_path = OUT_DIR / 'zero_day_labels.txt'
    labels_path.write_text('\n'.join(zero_day_types))
    print(f"Saved: {labels_path.resolve()}")


if __name__ == '__main__':
    main()
