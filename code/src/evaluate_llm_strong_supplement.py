"""Export operating points and ROC coordinates for the saved 1,000-flow run."""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).parent))
from data_prep import COL_NAMES  # noqa: E402
from run_llm_strong import (  # noqa: E402
    RAW_PATH,
    REPO_ROOT,
    ZERO_DAY_PATH,
    KDD_TEST_PATH,
    load_sample,
)

RESULTS_DIR = REPO_ROOT / "results"
CHECKPOINTS_DIR = REPO_ROOT / "checkpoints"
FPR_TARGET = 0.01


def load_jsonl_by_key(path, key_name):
    records = {}
    with path.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            try:
                record = json.loads(line)
                key = record[key_name]
            except (json.JSONDecodeError, KeyError) as error:
                raise RuntimeError(f"Malformed record at {path}:{line_number}: {error}") from error
            if key in records:
                raise RuntimeError(f"Duplicate key {key!r} in {path}")
            records[key] = record
    return records


def main():
    sample = load_sample()
    zero_day = pd.read_csv(ZERO_DAY_PATH)
    test = pd.read_csv(KDD_TEST_PATH, names=COL_NAMES, header=None)
    zero_day["label"] = zero_day["label"].astype(str).str.strip()
    test["label"] = test["label"].astype(str).str.strip()
    normal = test.loc[test["label"] == "normal"].reset_index(drop=True)
    feature_columns = [
        column for column in COL_NAMES if column not in ("label", "difficulty")
    ]

    flow_rows = []
    labels = []
    for flow in sample:
        frame = zero_day if flow["source"] == "zero_day" else normal
        row = frame.iloc[flow["source_index"]]
        flow_rows.append(row[feature_columns].to_dict())
        labels.append(int(flow["y_true"]))
    labels = np.asarray(labels, dtype=np.int8)
    features = pd.DataFrame(flow_rows, columns=feature_columns)

    raw = load_jsonl_by_key(RAW_PATH, "flow_id")
    expected_ids = {flow["flow_id"] for flow in sample}
    if set(raw) != expected_ids:
        raise RuntimeError("Saved qwen raw outputs do not match the fixed 1,000-flow sample")
    qwen_scores = np.asarray(
        [
            int(raw[flow["flow_id"]]["parsed_score"])
            if raw[flow["flow_id"]]["parse_ok"]
            else 0
            for flow in sample
        ],
        dtype=float,
    ) / 100.0
    qwen_native = (qwen_scores >= 0.5).astype(np.int8)

    preprocessor = joblib.load(CHECKPOINTS_DIR / "feature_preprocessor.joblib")
    transformed = preprocessor.transform(features)
    xgb = XGBClassifier()
    xgb.load_model(str(CHECKPOINTS_DIR / "xgboost_baseline.json"))
    xgb_scores = xgb.predict_proba(transformed)[:, 1]
    isolation_forest = joblib.load(CHECKPOINTS_DIR / "isolation_forest.joblib")
    if_scores = -isolation_forest.decision_function(transformed)
    if_native = (isolation_forest.predict(transformed) == -1).astype(np.int8)

    zero_day_cache = load_jsonl_by_key(
        REPO_ROOT / "logs" / "agent_raw_predictions.jsonl", "index"
    )
    normal_cache = load_jsonl_by_key(
        REPO_ROOT / "logs" / "agent_normal_predictions.jsonl", "index"
    )
    distilbert_scores = []
    distilbert_native = []
    for flow in sample:
        cache = zero_day_cache if flow["source"] == "zero_day" else normal_cache
        record = cache.get(flow["source_index"])
        if record is None:
            raise RuntimeError(
                f"Distilbert cache missing {flow['source']} index {flow['source_index']}"
            )
        predicted = int(bool(record["predicted_attack"]))
        confidence = float(record["confidence"])
        distilbert_native.append(predicted)
        distilbert_scores.append(confidence if predicted else 1.0 - confidence)

    models = {
        "XGBoost": (np.asarray(xgb_scores), (xgb_scores >= 0.5).astype(np.int8), "score >= 0.5"),
        "Isolation Forest": (np.asarray(if_scores), if_native, "IsolationForest.predict"),
        "Original distilbert agent": (
            np.asarray(distilbert_scores),
            np.asarray(distilbert_native, dtype=np.int8),
            "cached top-label prediction",
        ),
        "qwen2.5:7b": (qwen_scores, qwen_native, "parsed malicious probability >= 50"),
    }

    operating_rows = []
    grid = np.linspace(0.0, 1.0, 1001)
    roc_data = {"fpr_grid": grid}
    for model_name, (scores, native_prediction, native_threshold) in models.items():
        fpr_curve, tpr_curve, _ = roc_curve(labels, scores)
        eligible = np.flatnonzero(fpr_curve <= FPR_TARGET)
        index = int(eligible[-1])
        tp = int(np.sum((labels == 1) & (native_prediction == 1)))
        fp = int(np.sum((labels == 0) & (native_prediction == 1)))
        tn = int(np.sum((labels == 0) & (native_prediction == 0)))
        fn = int(np.sum((labels == 1) & (native_prediction == 0)))
        operating_rows.append(
            {
                "model": model_name,
                "n_flows": len(sample),
                "n_zero_day": int(labels.sum()),
                "n_normal": int((labels == 0).sum()),
                "Recall_at_FPR_1pct": float(tpr_curve[index]),
                "Achieved_FPR_at_Recall_1pct": float(fpr_curve[index]),
                "Native_threshold": native_threshold,
                "TPR_native": tp / (tp + fn),
                "FPR_native": fp / (fp + tn),
                "TP": tp,
                "FP": fp,
                "TN": tn,
                "FN": fn,
            }
        )
        roc_data[f"{model_name}_tpr"] = np.interp(grid, fpr_curve, tpr_curve)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(operating_rows).to_csv(
        RESULTS_DIR / "llm_strong_operating_points.csv", index=False
    )
    pd.DataFrame(roc_data).to_csv(
        RESULTS_DIR / "llm_strong_roc_sample.csv", index=False
    )
    print(pd.DataFrame(operating_rows).to_string(index=False), flush=True)
    print(f"Saved same-sample ROC data: {RESULTS_DIR / 'llm_strong_roc_sample.csv'}")


if __name__ == "__main__":
    main()
