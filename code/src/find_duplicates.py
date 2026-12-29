"""Identify zero-day rows duplicated by training or normal test features."""
from collections import defaultdict
from pathlib import Path

import pandas as pd

from data_prep import COL_NAMES

ROOT = Path(__file__).parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FEATURE_COLS = [column for column in COL_NAMES if column not in ("label", "difficulty")]


def _read_local(path):
    frame = pd.read_csv(path, names=COL_NAMES, header=None)
    frame = frame.drop(columns=["difficulty"], errors="ignore")
    frame["label"] = frame["label"].astype(str).str.strip()
    return frame


def _feature_keys(frame):
    for row in frame[FEATURE_COLS].itertuples(index=False, name=None):
        yield tuple(None if pd.isna(value) else value for value in row)


def main():
    train = _read_local(DATA_DIR / "KDDTrain+.txt")
    test = _read_local(DATA_DIR / "KDDTest+.txt")

    train_attacks = set(train.loc[train["label"] != "normal", "label"])
    test_attacks = set(test.loc[test["label"] != "normal", "label"])
    zero_day_types = test_attacks - train_attacks
    d_z = test.loc[test["label"].isin(zero_day_types)].copy()
    d_n = test.loc[test["label"] == "normal"].copy()

    train_by_key = defaultdict(list)
    for row_index, (key, label) in enumerate(zip(_feature_keys(train), train["label"])):
        train_by_key[key].append((row_index, label))

    normal_by_key = defaultdict(list)
    for row_index, key in zip(d_n.index, _feature_keys(d_n)):
        normal_by_key[key].append(int(row_index))

    output_rows = []
    for dz_index, (test_row_index, row, key) in enumerate(
        zip(d_z.index, d_z.to_dict("records"), _feature_keys(d_z))
    ):
        train_matches = train_by_key.get(key, [])
        normal_matches = normal_by_key.get(key, [])
        if not train_matches and not normal_matches:
            continue

        label = str(row["label"])
        matched_train_labels = sorted({str(match_label) for _, match_label in train_matches})
        train_conflict = any(str(match_label) != label for _, match_label in train_matches)
        normal_conflict = bool(normal_matches) and label != "normal"
        output_rows.append(
            {
                "dz_index": int(dz_index),
                "kddtest_row_index": int(test_row_index),
                "attack_type": label,
                "duplicate_of_kddtrain": bool(train_matches),
                "duplicate_of_dn": bool(normal_matches),
                "matched_train_rows": ",".join(str(i) for i, _ in train_matches),
                "matched_train_labels": ",".join(matched_train_labels),
                "matched_dn_test_rows": ",".join(str(i) for i in normal_matches),
                "label_conflict_train": bool(train_conflict),
                "label_conflict_dn": bool(normal_conflict),
                "label_conflict": bool(train_conflict or normal_conflict),
            }
        )

    columns = [
        "dz_index",
        "kddtest_row_index",
        "attack_type",
        "duplicate_of_kddtrain",
        "duplicate_of_dn",
        "matched_train_rows",
        "matched_train_labels",
        "matched_dn_test_rows",
        "label_conflict_train",
        "label_conflict_dn",
        "label_conflict",
    ]
    duplicates = pd.DataFrame(output_rows, columns=columns)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = RESULTS_DIR / "dz_duplicates.csv"
    duplicates.to_csv(output_path, index=False)

    print(f"D_Z rows: {len(d_z)}; D_N rows: {len(d_n)}")
    print(f"D_Z rows matching KDDTrain+ features: {int(duplicates['duplicate_of_kddtrain'].sum())}")
    print(f"D_Z rows matching D_N features: {int(duplicates['duplicate_of_dn'].sum())}")
    print(f"Unique D_Z rows matching either set: {len(duplicates)}")
    print(f"Rows with any label conflict: {int(duplicates['label_conflict'].sum())}")
    print(
        "Rows with KDDTrain+ label conflict: "
        f"{int(duplicates['label_conflict_train'].sum())}"
    )
    print(f"Rows with D_N label conflict: {int(duplicates['label_conflict_dn'].sum())}")
    if not duplicates.empty:
        summary = (
            duplicates.groupby("attack_type", sort=True)
            .agg(
                duplicate_train=("duplicate_of_kddtrain", "sum"),
                duplicate_dn=("duplicate_of_dn", "sum"),
                duplicate_either=("attack_type", "size"),
                label_conflicts=("label_conflict", "sum"),
            )
        )
        print("\nDuplicate counts by attack type:")
        print(summary.to_string())
    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
