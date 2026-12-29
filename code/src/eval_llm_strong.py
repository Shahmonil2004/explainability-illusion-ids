"""Evaluate qwen2.5 and baselines on the same fixed D_M sample."""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).parent))
from data_prep import COL_NAMES  # noqa: E402
from run_llm_strong import (  # noqa: E402
    RAW_PATH,
    REPO_ROOT,
    SAMPLE_PATH,
    SAMPLE_SIZE,
    SEED,
    load_flow_rows,
    load_sample,
    timestamp,
)

RESULTS_DIR = REPO_ROOT / "results"
LOGS_DIR = REPO_ROOT / "logs"
CHECKPOINTS_DIR = REPO_ROOT / "checkpoints"
XGB_PATH = CHECKPOINTS_DIR / "xgboost_baseline.json"
IF_PATH = CHECKPOINTS_DIR / "isolation_forest.joblib"
PREPROCESSOR_PATH = CHECKPOINTS_DIR / "feature_preprocessor.joblib"
ZD_CACHE_PATH = LOGS_DIR / "agent_raw_predictions.jsonl"
NORMAL_CACHE_PATH = LOGS_DIR / "agent_normal_predictions.jsonl"
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 2026
AUDIT_SIZE = 24
AUDIT_SEED = 42
FPR_TARGET = 0.01
WILSON_Z = 1.959963984540054


def read_jsonl(path):
    records = {}
    with path.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            try:
                record = json.loads(line)
                key = record["flow_id"] if "flow_id" in record else record["index"]
            except (json.JSONDecodeError, KeyError) as error:
                raise RuntimeError(f"Malformed JSONL at {path}:{line_number}: {error}") from error
            if key in records:
                raise RuntimeError(f"Duplicate key {key!r} in {path}")
            records[key] = record
    return records


def model_scores(features):
    for path in (XGB_PATH, IF_PATH, PREPROCESSOR_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Required baseline checkpoint missing: {path}")
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    x_features = preprocessor.transform(features)

    xgb_model = XGBClassifier()
    xgb_model.load_model(str(XGB_PATH))
    xgb_scores = xgb_model.predict_proba(x_features)[:, 1]

    isolation_forest = joblib.load(IF_PATH)
    if_scores = -isolation_forest.decision_function(x_features)
    return {
        "XGBoost": np.asarray(xgb_scores, dtype=float),
        "Isolation Forest": np.asarray(if_scores, dtype=float),
    }


def load_distilbert_scores(sample):
    for path in (ZD_CACHE_PATH, NORMAL_CACHE_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Original distilbert prediction cache missing: {path}")
    zero_day_cache = read_jsonl(ZD_CACHE_PATH)
    normal_cache = read_jsonl(NORMAL_CACHE_PATH)
    scores = []
    for flow in sample:
        cache = zero_day_cache if flow["source"] == "zero_day" else normal_cache
        record = cache.get(flow["source_index"])
        if record is None:
            raise RuntimeError(
                f"Distilbert cache missing {flow['source']} index {flow['source_index']}"
            )
        predicted_attack = bool(record["predicted_attack"])
        confidence = float(record["confidence"])
        scores.append(confidence if predicted_attack else 1.0 - confidence)
    return np.asarray(scores, dtype=float)


def stratified_bootstrap_ci(labels, scores, n_resamples=BOOTSTRAP_RESAMPLES):
    labels = np.asarray(labels, dtype=np.int8)
    scores = np.asarray(scores, dtype=float)
    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)
    if not len(positive) or not len(negative):
        raise ValueError("AUROC requires both classes in the sample")

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    estimates = np.empty(n_resamples, dtype=float)
    for index in range(n_resamples):
        resampled_positive = rng.choice(positive, size=len(positive), replace=True)
        resampled_negative = rng.choice(negative, size=len(negative), replace=True)
        indices = np.concatenate((resampled_positive, resampled_negative))
        estimates[index] = roc_auc_score(labels[indices], scores[indices])
    lower, upper = np.quantile(estimates, [0.025, 0.975])
    return float(lower), float(upper)


def wilson_interval(successes, trials):
    if trials <= 0:
        raise ValueError("Wilson interval requires at least one observation")
    proportion = successes / trials
    denominator = 1.0 + WILSON_Z**2 / trials
    center = (proportion + WILSON_Z**2 / (2.0 * trials)) / denominator
    half_width = (
        WILSON_Z
        * np.sqrt(
            proportion * (1.0 - proportion) / trials
            + WILSON_Z**2 / (4.0 * trials**2)
        )
        / denominator
    )
    return float(max(0.0, center - half_width)), float(min(1.0, center + half_width))


def recall_at_fpr(labels, scores, target=FPR_TARGET):
    false_positive_rate, true_positive_rate, _ = roc_curve(labels, scores)
    eligible = np.flatnonzero(false_positive_rate <= target)
    if not len(eligible):
        return 0.0, 0.0
    selected = eligible[-1]
    return float(true_positive_rate[selected]), float(false_positive_rate[selected])


def select_audit_flows(sample, raw_by_flow_id, protocol_by_flow_id):
    labels = np.asarray([flow["y_true"] for flow in sample], dtype=np.int8)
    indices = np.arange(len(sample))
    from sklearn.model_selection import StratifiedShuffleSplit

    splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=AUDIT_SIZE, random_state=AUDIT_SEED
    )
    _, selected_indices = next(splitter.split(indices, labels))
    rows = []
    for index in selected_indices:
        flow = sample[int(index)]
        raw_record = raw_by_flow_id[flow["flow_id"]]
        rationale = str(raw_record.get("rationale", "")).strip()
        protocol = str(protocol_by_flow_id[flow["flow_id"]]).lower()
        rows.append(
            {
                "flow_id": flow["flow_id"],
                "y_true": int(flow["y_true"]),
                "label": flow["label"],
                "protocol": protocol,
                "rationale": rationale,
                "mentions_actual_protocol": protocol in rationale.lower(),
            }
        )
    return rows


def evaluate(smoke_test=False):
    if smoke_test:
        assert stratified_bootstrap_ci(
            np.asarray([0, 0, 1, 1]), np.asarray([0.1, 0.3, 0.7, 0.9]), 20
        )[0] <= 1.0
        assert wilson_interval(3, 24)[0] < wilson_interval(3, 24)[1]
        print("eval_llm_strong smoke test: PASS")
        return

    sample = load_sample()
    raw_by_flow_id = read_jsonl(RAW_PATH)
    expected_ids = {flow["flow_id"] for flow in sample}
    if set(raw_by_flow_id) != expected_ids:
        raise RuntimeError(
            f"Raw inference rows do not exactly match the 1,000-flow sample: "
            f"got={len(raw_by_flow_id)}, expected={len(expected_ids)}"
        )

    labels = np.asarray([flow["y_true"] for flow in sample], dtype=np.int8)
    raw_scores = np.asarray(
        [
            float(raw_by_flow_id[flow["flow_id"]]["parsed_score"])
            if raw_by_flow_id[flow["flow_id"]]["parse_ok"]
            else 0.0
            for flow in sample
        ],
        dtype=float,
    )
    parsed_mask = np.asarray(
        [bool(raw_by_flow_id[flow["flow_id"]]["parse_ok"]) for flow in sample],
        dtype=bool,
    )
    if any(
        parsed_mask[index]
        != (raw_by_flow_id[flow["flow_id"]]["parsed_score"] is not None)
        for index, flow in enumerate(sample)
    ):
        raise RuntimeError("Raw output parse_ok/parsed_score fields are inconsistent")
    scores = {
        "qwen2.5:7b": raw_scores / 100.0,
    }

    flow_rows = load_flow_rows()
    if [flow["flow_id"] for flow, _ in flow_rows] != [
        flow["flow_id"] for flow in sample
    ]:
        raise RuntimeError("Feature-row order differs from the saved sample")
    feature_columns = [
        column for column in COL_NAMES if column not in ("label", "difficulty")
    ]
    features = pd.DataFrame(
        [row[feature_columns].to_dict() for _, row in flow_rows],
        columns=feature_columns,
    )
    scores.update(model_scores(features))
    scores["Original distilbert agent"] = load_distilbert_scores(sample)

    metrics_rows = []
    for model_name, model_score in scores.items():
        auroc = float(roc_auc_score(labels, model_score))
        ci_low, ci_high = stratified_bootstrap_ci(labels, model_score)
        result = {
            "model": model_name,
            "n_flows": int(len(sample)),
            "n_zero_day": int(labels.sum()),
            "n_normal": int((labels == 0).sum()),
            "AUROC": auroc,
            "AUROC_CI95_low": ci_low,
            "AUROC_CI95_high": ci_high,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
        }
        if model_name == "qwen2.5:7b":
            predicted = model_score >= 0.5
            tp = int(np.sum((labels == 1) & predicted))
            fp = int(np.sum((labels == 0) & predicted))
            fn = int(np.sum((labels == 1) & ~predicted))
            tn = int(np.sum((labels == 0) & ~predicted))
            tpr_at_50 = tp / (tp + fn)
            fpr_at_50 = fp / (fp + tn)
            recall_1pct, achieved_fpr = recall_at_fpr(labels, model_score)
            latencies = [
                float(raw_by_flow_id[flow["flow_id"]]["latency_sec"])
                for flow in sample
            ]
            result.update(
                {
                    "Recall_at_FPR_1pct": recall_1pct,
                    "Achieved_FPR_at_Recall_1pct": achieved_fpr,
                    "TPR_at_threshold_50": tpr_at_50,
                    "FPR_at_threshold_50": fpr_at_50,
                    "Precision_at_threshold_50": (
                        tp / (tp + fp) if tp + fp else 0.0
                    ),
                    "Parse_failure_rate": float(1.0 - parsed_mask.mean()),
                    "Parse_failures": int((~parsed_mask).sum()),
                    "Median_latency_sec": float(np.median(latencies)),
                    "Invalid_scores_scored_as": 0.0,
                    "Confusion_at_threshold_50": {
                        "TP": tp,
                        "FP": fp,
                        "TN": tn,
                        "FN": fn,
                    },
                }
            )
        metrics_rows.append(result)

    protocol_by_flow_id = {
        flow["flow_id"]: row["protocol_type"] for flow, row in flow_rows
    }
    audit_rows = select_audit_flows(sample, raw_by_flow_id, protocol_by_flow_id)
    audit_successes = sum(row["mentions_actual_protocol"] for row in audit_rows)
    audit_low, audit_high = wilson_interval(audit_successes, len(audit_rows))
    audit_summary = {
        "criterion": (
            "Rationale contains the flow's actual transport protocol as a "
            "case-insensitive substring."
        ),
        "n": len(audit_rows),
        "successes": int(audit_successes),
        "proportion": float(audit_successes / len(audit_rows)),
        "wilson_95_ci_low": audit_low,
        "wilson_95_ci_high": audit_high,
        "sampling_seed": AUDIT_SEED,
        "stratified_by": "zero-day vs normal",
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_payload = {
        "generated_at": timestamp(),
        "sample_path": SAMPLE_PATH.relative_to(REPO_ROOT).as_posix(),
        "sample_seed": SEED,
        "sample_size": SAMPLE_SIZE,
        "sample_counts": {"zero_day": int(labels.sum()), "normal": int((labels == 0).sum())},
        "parse_failure_score_policy": (
            "Unparseable model outputs are retained in the exact 1,000-flow "
            "AUROC calculation with score 0, and separately counted."
        ),
        "models": metrics_rows,
        "rationale_audit": audit_summary,
    }
    (RESULTS_DIR / "llm_strong_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2),
        encoding="utf-8",
    )
    pd.DataFrame(metrics_rows).to_csv(
        RESULTS_DIR / "llm_strong_metrics.csv", index=False
    )
    pd.DataFrame(audit_rows).to_csv(
        RESULTS_DIR / "llm_strong_rationale_audit.csv", index=False
    )
    print(json.dumps(metrics_payload, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Exercise metric helpers without requiring completed inference",
    )
    args = parser.parse_args()
    evaluate(smoke_test=args.smoke_test)


if __name__ == "__main__":
    main()
