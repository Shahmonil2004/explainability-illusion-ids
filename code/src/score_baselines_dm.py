"""Score saved baseline checkpoints on D_M and recompute deduplicated metrics.

The script uses only the local NSL-KDD copies, saved baseline checkpoints,
and cached DistilBERT predictions. It does not train models or call an LLM.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from xgboost import XGBClassifier

from data_prep import COL_NAMES

ROOT = Path(__file__).parent.parent
DATA_DIR = ROOT / "data"
CHECKPOINT_DIR = ROOT / "checkpoints"
LOGS_DIR = ROOT / "logs"
RESULTS_DIR = ROOT / "results"
FEATURE_COLUMNS = [
    column for column in COL_NAMES if column not in ("label", "difficulty")
]
FPR_TARGET = 0.01
MODEL_SPECS = {
    "XGBoost": ("xgb_score", "xgb_default"),
    "Isolation Forest seed 42": ("if_score_seed42", "if_default_seed42"),
    "Isolation Forest seed 123": ("if_score_seed123", "if_default_seed123"),
    "Isolation Forest seed 456": ("if_score_seed456", "if_default_seed456"),
    "DistilBERT agent": ("distilbert_score", "distilbert_default"),
}
METRIC_KEYS = (
    "AUROC",
    "AUPRC",
    "Recall_at_FPR_1pct",
    "achieved_FPR_at_Recall_1pct",
    "Native_TPR",
    "Native_FPR",
    "Native_precision",
)


def _read_local(path):
    frame = pd.read_csv(path, names=COL_NAMES, header=None)
    frame = frame.drop(columns=["difficulty"], errors="ignore")
    frame["label"] = frame["label"].astype(str).str.strip()
    return frame


def _load_cache(path, expected_count, expected_labels):
    cache = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            cache[int(record["index"])] = record

    expected_indices = set(range(expected_count))
    if set(cache) != expected_indices:
        raise ValueError(
            f"{path.name} has {len(cache)} unique indices; expected "
            f"{expected_count} contiguous indices"
        )
    for index, expected_label in enumerate(expected_labels):
        if cache[index]["true_label"] != expected_label:
            raise ValueError(
                f"{path.name} label mismatch at index {index}: "
                f"{cache[index]['true_label']!r} != {expected_label!r}"
            )
    return cache


def _load_dm():
    train = _read_local(DATA_DIR / "KDDTrain+.txt")
    test = _read_local(DATA_DIR / "KDDTest+.txt")
    train_attack_types = set(train.loc[train["label"] != "normal", "label"])
    test_attack_types = set(test.loc[test["label"] != "normal", "label"])
    zero_day_types = test_attack_types - train_attack_types

    d_z = test.loc[test["label"].isin(zero_day_types)].copy().reset_index(drop=True)
    d_n = test.loc[test["label"] == "normal"].copy().reset_index(drop=True)
    d_z["source"] = "zero_day"
    d_z["source_index"] = np.arange(len(d_z), dtype=int)
    d_z["y_true"] = 1
    d_n["source"] = "normal"
    d_n["source_index"] = np.arange(len(d_n), dtype=int)
    d_n["y_true"] = 0
    d_m = pd.concat([d_z, d_n], ignore_index=True)

    if (len(d_z), len(d_n), len(d_m)) != (3750, 9711, 13461):
        raise ValueError(
            f"Unexpected D_M sizes: D_Z={len(d_z)}, D_N={len(d_n)}, "
            f"D_M={len(d_m)}"
        )
    return d_z, d_n, d_m


def _load_distilbert_scores(d_z, d_n):
    zd_cache = _load_cache(
        LOGS_DIR / "agent_raw_predictions.jsonl",
        len(d_z),
        d_z["label"].tolist(),
    )
    dn_cache = _load_cache(
        LOGS_DIR / "agent_normal_predictions.jsonl",
        len(d_n),
        d_n["label"].tolist(),
    )

    scores = []
    predictions = []
    for cache, count in ((zd_cache, len(d_z)), (dn_cache, len(d_n))):
        for index in range(count):
            record = cache[index]
            is_attack = bool(record["predicted_attack"])
            confidence = float(record["confidence"])
            predictions.append(int(is_attack))
            scores.append(confidence if is_attack else 1.0 - confidence)
    return np.asarray(scores, dtype=float), np.asarray(predictions, dtype=int)


def _compute_metrics(y_true, scores, native_predictions):
    fpr_curve, tpr_curve, _ = roc_curve(y_true, scores)
    point = max(int(np.searchsorted(fpr_curve, FPR_TARGET, side="right")) - 1, 0)
    tp = int(np.sum((y_true == 1) & (native_predictions == 1)))
    fp = int(np.sum((y_true == 0) & (native_predictions == 1)))
    positive_count = int(np.sum(y_true == 1))
    normal_count = int(np.sum(y_true == 0))
    return {
        "n_evaluated": int(len(y_true)),
        "n_zero_day": positive_count,
        "n_normal": normal_count,
        "AUROC": float(roc_auc_score(y_true, scores)),
        "AUPRC": float(average_precision_score(y_true, scores)),
        "Recall_at_FPR_1pct": float(tpr_curve[point]),
        "achieved_FPR_at_Recall_1pct": float(fpr_curve[point]),
        "Native_TPR": float(tp / positive_count),
        "Native_FPR": float(fp / normal_count),
        "Native_precision": float(tp / (tp + fp)) if tp + fp else 0.0,
    }


def _load_baseline_scores(d_m):
    preprocessor = joblib.load(CHECKPOINT_DIR / "feature_preprocessor.joblib")
    features = preprocessor.transform(d_m[FEATURE_COLUMNS])

    xgb_model = XGBClassifier()
    xgb_model.load_model(str(CHECKPOINT_DIR / "xgboost_baseline.json"))
    xgb_score = xgb_model.predict_proba(features)[:, 1]
    xgb_default = (xgb_score >= 0.5).astype(int)

    if_scores = {}
    if_defaults = {}
    for seed in (42, 123, 456):
        model = joblib.load(CHECKPOINT_DIR / f"isolation_forest_seed{seed}.joblib") \
            if seed != 42 else joblib.load(CHECKPOINT_DIR / "isolation_forest.joblib")
        if_scores[seed] = -model.decision_function(features)
        if_defaults[seed] = (model.predict(features) == -1).astype(int)

    distilbert_score, distilbert_default = _load_distilbert_scores(
        d_m.loc[d_m["source"] == "zero_day"].reset_index(drop=True),
        d_m.loc[d_m["source"] == "normal"].reset_index(drop=True),
    )
    return (
        xgb_score,
        xgb_default,
        if_scores,
        if_defaults,
        distilbert_score,
        distilbert_default,
    )


def _validate_full_metrics(full_metrics, seed_metrics):
    saved = pd.read_csv(RESULTS_DIR / "dm_metrics.csv").set_index("model")
    expected = {
        "XGBoost": full_metrics["XGBoost"],
        "IsolationForest": full_metrics["Isolation Forest seed 42"],
        "LLM_agent": full_metrics["DistilBERT agent"],
    }
    comparison_keys = (
        ("AUROC", "AUROC"),
        ("AUPRC", "AUPRC"),
        ("FPR_default_threshold", "Native_FPR"),
        ("Recall_at_FPR_1pct", "Recall_at_FPR_1pct"),
        ("achieved_FPR_at_that_point", "achieved_FPR_at_Recall_1pct"),
    )
    differences = []
    for saved_name, calculated in expected.items():
        for saved_key, calculated_key in comparison_keys:
            expected_value = float(saved.loc[saved_name, saved_key])
            actual_value = float(calculated[calculated_key])
            if abs(expected_value - actual_value) > 1.1e-6:
                differences.append(
                    f"{saved_name}.{saved_key}: saved={expected_value:.9f}, "
                    f"recomputed={actual_value:.9f}"
                )

    seed_summary = pd.read_csv(RESULTS_DIR / "all_models_seed_summary.csv")
    if_row = seed_summary.loc[seed_summary["model"] == "IsolationForest"].iloc[0]
    if_metrics = [
        seed_metrics[f"Isolation Forest seed {seed}"] for seed in (42, 123, 456)
    ]
    for metric_key, summary_key, std_key in (
        ("AUROC", "AUROC_mean", "AUROC_std"),
        ("AUPRC", "AUPRC_mean", "AUPRC_std"),
        ("Recall_at_FPR_1pct", "Recall@FPR1%_mean", "Recall@FPR1%_std"),
        ("Native_FPR", "FPR_default_mean", "FPR_default_std"),
    ):
        values = np.asarray([metric[metric_key] for metric in if_metrics])
        for key, value in (
            (summary_key, float(values.mean())),
            (std_key, float(values.std(ddof=1))),
        ):
            expected_value = float(if_row[key])
            if abs(expected_value - value) > 1.1e-6:
                differences.append(
                    f"all_models_seed_summary.IsolationForest.{key}: "
                    f"saved={expected_value:.9f}, recomputed={value:.9f}"
                )
    if differences:
        raise RuntimeError(
            "Full-D_M recomputation did not reproduce saved results:\n"
            + "\n".join(differences)
        )


def _validate_full_per_class(d_z, class_predictions):
    saved = pd.read_csv(RESULTS_DIR / "dm_per_class_recall.csv").set_index("attack_type")
    labels = d_z["label"].to_numpy()
    for attack_type in saved.index:
        mask = labels == attack_type
        expected_count = int(saved.loc[attack_type, "n_flows"])
        if int(mask.sum()) != expected_count:
            raise RuntimeError(
                f"Per-class count mismatch for {attack_type}: "
                f"saved={expected_count}, recomputed={int(mask.sum())}"
            )
        for prediction_key, saved_key in (
            ("XGBoost", "XGBoost_recall"),
            ("Isolation Forest seed 42", "IsolationForest_recall"),
            ("DistilBERT agent", "LLM_recall (reused cached predictions)"),
        ):
            actual = float(class_predictions[prediction_key][:len(d_z)][mask].mean())
            expected = float(saved.loc[attack_type, saved_key])
            if abs(round(actual, 4) - expected) > 1e-8:
                raise RuntimeError(
                    f"Per-class recall mismatch for {attack_type}/{prediction_key}: "
                    f"saved={expected:.4f}, recomputed={actual:.4f}"
                )


def _pair_metric_rows(full_metrics, dedup_metrics):
    rows = []
    for model_name, full in full_metrics.items():
        dedup = dedup_metrics[model_name]
        row = {
            "section": "overall",
            "model": model_name,
            "seed": _seed_label(model_name),
            "attack_type": "",
        }
        for key in ("n_evaluated", "n_zero_day", "n_normal"):
            row[f"full_{key}"] = full[key]
            row[f"dedup_{key}"] = dedup[key]
            row[f"delta_{key}"] = dedup[key] - full[key]
        for key in METRIC_KEYS:
            row[f"full_{key}"] = full[key]
            row[f"dedup_{key}"] = dedup[key]
            row[f"delta_{key}"] = dedup[key] - full[key]
            if f"{key}_std" in full:
                row[f"full_{key}_std"] = full[f"{key}_std"]
                row[f"dedup_{key}_std"] = dedup[f"{key}_std"]
        rows.append(row)
    return rows


def _seed_label(model_name):
    if model_name == "Isolation Forest (3-seed mean)":
        return "42,123,456"
    if "seed " in model_name:
        return model_name.rsplit(" ", 1)[-1]
    return ""


def _per_class_rows(labels, y_true, keep_mask, predictions):
    rows = []
    attack_types = sorted(set(labels[y_true == 1]))
    for attack_type in attack_types:
        full_mask = (y_true == 1) & (labels == attack_type)
        dedup_mask = full_mask & keep_mask
        for model_name, prediction in predictions.items():
            full_recall = float(prediction[full_mask].mean())
            dedup_recall = float(prediction[dedup_mask].mean())
            rows.append(
                {
                    "section": "per_class",
                    "model": model_name,
                    "seed": _seed_label(model_name),
                    "attack_type": attack_type,
                    "full_n_flows": int(full_mask.sum()),
                    "dedup_n_flows": int(dedup_mask.sum()),
                    "delta_n_flows": int(dedup_mask.sum() - full_mask.sum()),
                    "full_recall": full_recall,
                    "dedup_recall": dedup_recall,
                    "delta_recall": dedup_recall - full_recall,
                }
            )
    return rows


def main():
    d_z, d_n, d_m = _load_dm()
    duplicate_path = RESULTS_DIR / "dz_duplicates.csv"
    duplicate_rows = pd.read_csv(duplicate_path)
    duplicate_indices = set(duplicate_rows["dz_index"].astype(int))
    if len(duplicate_indices) != 79:
        raise ValueError(
            f"Expected 79 unique duplicate D_Z rows; found {len(duplicate_indices)}"
        )

    (
        xgb_score,
        xgb_default,
        if_scores,
        if_defaults,
        distilbert_score,
        distilbert_default,
    ) = _load_baseline_scores(d_m)
    y_true = d_m["y_true"].to_numpy(dtype=int)
    labels = d_m["label"].to_numpy()
    source = d_m["source"].to_numpy()
    source_index = d_m["source_index"].to_numpy(dtype=int)

    scores = {
        "XGBoost": xgb_score,
        "Isolation Forest seed 42": if_scores[42],
        "Isolation Forest seed 123": if_scores[123],
        "Isolation Forest seed 456": if_scores[456],
        "DistilBERT agent": distilbert_score,
    }
    predictions = {
        "XGBoost": xgb_default,
        "Isolation Forest seed 42": if_defaults[42],
        "Isolation Forest seed 123": if_defaults[123],
        "Isolation Forest seed 456": if_defaults[456],
        "DistilBERT agent": distilbert_default,
    }
    full_metrics = {
        name: _compute_metrics(y_true, scores[name], predictions[name])
        for name in MODEL_SPECS
    }

    seed_metrics = {
        f"Isolation Forest seed {seed}": full_metrics[f"Isolation Forest seed {seed}"]
        for seed in (42, 123, 456)
    }
    _validate_full_metrics(full_metrics, seed_metrics)
    _validate_full_per_class(d_z, predictions)

    row_scores = pd.DataFrame(
        {
            "d_m_index": np.arange(len(d_m), dtype=int),
            "source": source,
            "source_index": source_index,
            "y_true": y_true,
            "label": labels,
            "xgb_score": xgb_score,
            "if_score_seed42": if_scores[42],
            "if_score_seed123": if_scores[123],
            "if_score_seed456": if_scores[456],
            "distilbert_score": distilbert_score,
        }
    )

    keep_mask = np.ones(len(d_m), dtype=bool)
    keep_mask[np.fromiter(duplicate_indices, dtype=int)] = False
    dedup_metrics = {
        name: _compute_metrics(y_true[keep_mask], scores[name][keep_mask], predictions[name][keep_mask])
        for name in MODEL_SPECS
    }
    full_if_metrics = [seed_metrics[f"Isolation Forest seed {seed}"] for seed in (42, 123, 456)]
    dedup_if_metrics = [dedup_metrics[f"Isolation Forest seed {seed}"] for seed in (42, 123, 456)]
    full_metrics["Isolation Forest (3-seed mean)"] = {
        key: float(np.mean([metric[key] for metric in full_if_metrics]))
        for key in METRIC_KEYS
    }
    dedup_metrics["Isolation Forest (3-seed mean)"] = {
        key: float(np.mean([metric[key] for metric in dedup_if_metrics]))
        for key in METRIC_KEYS
    }
    for key in ("n_evaluated", "n_zero_day", "n_normal"):
        full_metrics["Isolation Forest (3-seed mean)"][key] = full_metrics[
            "Isolation Forest seed 42"
        ][key]
        dedup_metrics["Isolation Forest (3-seed mean)"][key] = dedup_metrics[
            "Isolation Forest seed 42"
        ][key]
    for key in METRIC_KEYS:
        full_metrics["Isolation Forest (3-seed mean)"][f"{key}_std"] = float(
            np.std([metric[key] for metric in full_if_metrics], ddof=1)
        )
        dedup_metrics["Isolation Forest (3-seed mean)"][f"{key}_std"] = float(
            np.std([metric[key] for metric in dedup_if_metrics], ddof=1)
        )

    metric_rows = _pair_metric_rows(full_metrics, dedup_metrics)
    metric_rows.extend(
        _per_class_rows(
            labels,
            y_true,
            keep_mask,
            {
                "XGBoost": xgb_default,
                "DistilBERT agent": distilbert_default,
            },
        )
    )
    for seed in (42, 123, 456):
        metric_rows.extend(
            _per_class_rows(
                labels,
                y_true,
                keep_mask,
                {f"Isolation Forest seed {seed}": if_defaults[seed]},
            )
        )
    mean_if_predictions = {
        "Isolation Forest (3-seed mean)": np.mean(
            np.column_stack([if_defaults[42], if_defaults[123], if_defaults[456]]),
            axis=1,
        )
    }
    metric_rows.extend(
        _per_class_rows(labels, y_true, keep_mask, mean_if_predictions)
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    row_scores.to_csv(RESULTS_DIR / "dm_rowlevel_scores.csv", index=False)
    pd.DataFrame(metric_rows).to_csv(
        RESULTS_DIR / "dm_metrics_dedup.csv", index=False
    )

    print("Full-D_M checkpoint/cache reproduction checks: PASS")
    print(f"D_M rows full/deduplicated: {len(d_m)}/{int(keep_mask.sum())}")
    print(f"D_Z rows full/deduplicated: {len(d_z)}/{int(keep_mask[:len(d_z)].sum())}")
    print(f"D_N rows full/deduplicated: {len(d_n)}/{len(d_n)}")
    print("\nOverall metrics (full, deduplicated, delta):")
    for model_name in full_metrics:
        if model_name == "Isolation Forest (3-seed mean)":
            continue
        full = full_metrics[model_name]
        dedup = dedup_metrics[model_name]
        print(
            f"{model_name}: AUROC {full['AUROC']:.6f} -> {dedup['AUROC']:.6f} "
            f"({dedup['AUROC'] - full['AUROC']:+.6f}); "
            f"AUPRC {full['AUPRC']:.6f} -> {dedup['AUPRC']:.6f} "
            f"({dedup['AUPRC'] - full['AUPRC']:+.6f}); "
            f"Recall@1% {full['Recall_at_FPR_1pct']:.6f} -> "
            f"{dedup['Recall_at_FPR_1pct']:.6f} "
            f"({dedup['Recall_at_FPR_1pct'] - full['Recall_at_FPR_1pct']:+.6f}); "
            f"achieved FPR {full['achieved_FPR_at_Recall_1pct']:.6f} -> "
            f"{dedup['achieved_FPR_at_Recall_1pct']:.6f}; "
            f"native TPR/FPR {full['Native_TPR']:.6f}/{full['Native_FPR']:.6f} "
            f"-> {dedup['Native_TPR']:.6f}/{dedup['Native_FPR']:.6f}"
        )
    print(
        "Isolation Forest 3-seed mean Recall@1%: "
        f"{full_metrics['Isolation Forest (3-seed mean)']['Recall_at_FPR_1pct']:.6f} "
        f"-> {dedup_metrics['Isolation Forest (3-seed mean)']['Recall_at_FPR_1pct']:.6f}"
    )
    for attack_type in ("saint", "snmpgetattack"):
        print(f"\nPer-class recall for {attack_type} (full -> deduplicated):")
        for model_name, prediction in predictions.items():
            full_mask = (y_true == 1) & (labels == attack_type)
            dedup_class_mask = full_mask & keep_mask
            print(
                f"  {model_name}: {prediction[full_mask].mean():.6f} -> "
                f"{prediction[dedup_class_mask].mean():.6f}"
            )
    print(f"\nSaved: {RESULTS_DIR / 'dm_rowlevel_scores.csv'}")
    print(f"Saved: {RESULTS_DIR / 'dm_metrics_dedup.csv'}")


if __name__ == "__main__":
    main()
