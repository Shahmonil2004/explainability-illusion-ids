"""
evaluate_dm.py
==============
Fixes a gap in the first evaluation: the original evaluation only used
D_Z (3,750 zero-day attack flows, ALL positive), so precision=1.0 was a
guaranteed artifact -- there were no normal flows to produce a false
positive against. This script builds D_M = D_Z u D_N (D_N = all 'normal'
flows from KDDTest+) and reports real FPR / AUROC / AUPRC / Recall@FPR=1%
for XGBoost, Isolation Forest, and the LLM agent pipeline on the mixed set.

No XGBoost checkpoint existed anywhere in the project before this script
(agent_experiment.py trained it, scored it once, and discarded the model
object -- never called save_model/pickle/joblib). This script retrains it
with the exact same deterministic config (same ColumnTransformer, same
hyperparameters, same random_state=42, same KDDTrain+) and saves it this
time, so "the right model" means a faithful reproduction, not a new one.

Isolation Forest is new to this project. It's fit on NORMAL-ONLY training
data (the standard, idiomatic way to use it for anomaly/zero-day
detection), unlike XGBoost's fully-supervised training -- a genuine
"never saw an attack during training" baseline.
"""
import sys
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).parent))
from data_prep import load_raw, COL_NAMES  # noqa: E402
from agent_experiment import MultiAgentIDS  # noqa: E402

REPO_ROOT = Path(__file__).parent.parent
DATA_DIR = REPO_ROOT / 'data'
LOGS_DIR = REPO_ROOT / 'logs'
CKPT_DIR = REPO_ROOT / 'checkpoints'
RESULTS_DIR = REPO_ROOT / 'results'

XGB_CKPT_PATH = CKPT_DIR / 'xgboost_baseline.json'
IFOREST_CKPT_PATH = CKPT_DIR / 'isolation_forest.joblib'
PREPROCESSOR_CKPT_PATH = CKPT_DIR / 'feature_preprocessor.joblib'

ZD_PRED_CACHE = LOGS_DIR / 'agent_raw_predictions.jsonl'       # existing, D_Z only -- reused as-is
DN_PRED_CACHE = LOGS_DIR / 'agent_normal_predictions.jsonl'    # new, D_N -- built here, resumable

CATEGORICAL_COLS = ['protocol_type', 'service', 'flag']
FEATURE_COLS = [c for c in COL_NAMES if c not in ('label', 'difficulty')]
FPR_TARGET = 0.01


# ─────────────────────────────────────────────────────────────────────
# Build D_N, D_Z, D_M
# ─────────────────────────────────────────────────────────────────────
def build_dm():
    train_df, test_df = load_raw()
    zero_day_df = pd.read_csv(DATA_DIR / 'zero_day_test.csv')

    d_n = test_df[test_df['label'] == 'normal'].reset_index(drop=True).copy()
    d_z = zero_day_df.reset_index(drop=True).copy()

    d_z['y_true'] = 1
    d_z['source'] = 'zero_day'
    d_n['y_true'] = 0
    d_n['source'] = 'normal'

    d_m = pd.concat([d_z, d_n], ignore_index=True)
    print(f"D_Z (zero-day attacks): {len(d_z)}")
    print(f"D_N (normal, from KDDTest+): {len(d_n)}")
    print(f"D_M = D_Z u D_N: {len(d_m)}")
    return train_df, d_z, d_n, d_m


# ─────────────────────────────────────────────────────────────────────
# Preprocessor + models (trained + checkpointed here for the first time)
# ─────────────────────────────────────────────────────────────────────
def build_preprocessor(train_df):
    ct = ColumnTransformer(
        transformers=[('cat', OneHotEncoder(handle_unknown='ignore'), CATEGORICAL_COLS)],
        remainder='passthrough'
    )
    ct.fit(train_df[FEATURE_COLS])
    joblib.dump(ct, PREPROCESSOR_CKPT_PATH)
    print(f"Saved: {PREPROCESSOR_CKPT_PATH.resolve()}")
    return ct


def train_xgboost(train_df, ct):
    y_train = (train_df['label'] != 'normal').astype(int).values
    X_train = ct.transform(train_df[FEATURE_COLS])

    t0 = time.perf_counter()
    model = XGBClassifier(n_estimators=200, max_depth=6, eval_metric='logloss',
                           n_jobs=-1, random_state=42)
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    model.save_model(str(XGB_CKPT_PATH))
    print(f"[XGBoost] retrained (train_time={train_time:.1f}s) and saved: {XGB_CKPT_PATH.resolve()}")
    return model


def train_isolation_forest(train_df, ct):
    """Fit on NORMAL-ONLY rows -- standard anomaly-detection usage, and the
    more interesting baseline for a zero-day paper (never sees an attack
    label during training, unlike XGBoost)."""
    normal_df = train_df[train_df['label'] == 'normal']
    X_normal = ct.transform(normal_df[FEATURE_COLS])

    t0 = time.perf_counter()
    model = IsolationForest(n_estimators=100, contamination='auto',
                             random_state=42, n_jobs=-1)
    model.fit(X_normal)
    train_time = time.perf_counter() - t0

    joblib.dump(model, IFOREST_CKPT_PATH)
    print(f"[IsolationForest] trained on {len(normal_df)} normal-only rows "
          f"(train_time={train_time:.1f}s) and saved: {IFOREST_CKPT_PATH.resolve()}")
    return model


# ─────────────────────────────────────────────────────────────────────
# LLM predictions on D_M: reuse cached D_Z, compute fresh D_N
# ─────────────────────────────────────────────────────────────────────
def load_jsonl_cache(path):
    cache = {}
    if path.exists():
        with open(path, encoding='utf-8') as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    cache[rec['index']] = rec
                except Exception:
                    continue
    return cache


def get_llm_predictions_for_dm(d_z, d_n):
    if not ZD_PRED_CACHE.exists():
        raise FileNotFoundError(
            f"{ZD_PRED_CACHE} not found -- expected the existing D_Z LLM "
            f"predictions from the original agent_experiment.py run.")
    zd_cache = load_jsonl_cache(ZD_PRED_CACHE)
    if len(zd_cache) < len(d_z):
        raise RuntimeError(
            f"D_Z prediction cache only has {len(zd_cache)}/{len(d_z)} rows -- "
            f"the original run didn't finish. Re-run agent_experiment.py first.")
    print(f"[LLM] Reusing {len(zd_cache)} cached D_Z predictions from {ZD_PRED_CACHE.name}")

    dn_cache = load_jsonl_cache(DN_PRED_CACHE)
    n_dn = len(d_n)
    if len(dn_cache) < n_dn:
        print(f"[LLM] {len(dn_cache)}/{n_dn} D_N predictions cached; "
              f"computing the remaining {n_dn - len(dn_cache)} fresh...")
        agent = MultiAgentIDS()
        with open(DN_PRED_CACHE, 'a', encoding='utf-8') as f:
            for i in range(n_dn):
                if i in dn_cache:
                    continue
                row = d_n.iloc[i]
                text = agent.perception_agent(row)
                is_attack, confidence, latency_ms = agent.reasoning_agent(text, row)
                rec = {
                    'index': i,
                    'true_label': row['label'],
                    'predicted_attack': bool(is_attack),
                    'confidence': float(confidence),
                    'latency_ms': float(latency_ms),
                    'mode': agent.mode,
                }
                f.write(json.dumps(rec) + '\n')
                f.flush()
                dn_cache[i] = rec
                if (i + 1) % 200 == 0 or (i + 1) == n_dn:
                    print(f"[LLM/D_N] processed {i+1}/{n_dn} flows...")
    else:
        print(f"[LLM] All {n_dn} D_N predictions already cached in {DN_PRED_CACHE.name}")

    # Assemble, in the same row order as d_z then d_n (matches build_dm()'s D_M order)
    y_pred, scores = [], []
    for i in range(len(d_z)):
        rec = zd_cache[i]
        pred = 1 if rec['predicted_attack'] else 0
        conf = rec['confidence']
        score = conf if pred == 1 else (1.0 - conf)
        y_pred.append(pred)
        scores.append(score)
    for i in range(n_dn):
        rec = dn_cache[i]
        pred = 1 if rec['predicted_attack'] else 0
        conf = rec['confidence']
        score = conf if pred == 1 else (1.0 - conf)
        y_pred.append(pred)
        scores.append(score)

    return np.array(y_pred), np.array(scores), zd_cache, dn_cache


# ─────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────
def compute_metrics(model_name, y_true, scores, y_pred_default, n_normal, n_zero_day):
    fpr_default = float((y_pred_default[y_true == 0] == 1).mean()) if n_normal > 0 else float('nan')

    try:
        auroc = float(roc_auc_score(y_true, scores))
        auprc = float(average_precision_score(y_true, scores))
        fpr_curve, tpr_curve, _ = roc_curve(y_true, scores)
        idx = max(int(np.searchsorted(fpr_curve, FPR_TARGET, side='right')) - 1, 0)
        recall_at_fpr1 = float(tpr_curve[idx])
        achieved_fpr_at_idx = float(fpr_curve[idx])
    except Exception as e:
        print(f"  [{model_name}] WARNING: ROC/PR computation failed ({e})")
        auroc = auprc = recall_at_fpr1 = achieved_fpr_at_idx = float('nan')

    return {
        'model': model_name,
        'n_evaluated': int(len(y_true)),
        'n_normal': int(n_normal),
        'n_zero_day': int(n_zero_day),
        'FPR_default_threshold': round(fpr_default, 6),
        'AUROC': round(auroc, 6),
        'AUPRC': round(auprc, 6),
        f'Recall_at_FPR_{int(FPR_TARGET*100)}pct': round(recall_at_fpr1, 6),
        'achieved_FPR_at_that_point': round(achieved_fpr_at_idx, 6),
    }


def per_class_recall_table(d_z, xgb_pred_dz, if_pred_dz, zd_cache):
    labels = d_z['label'].values
    llm_pred_dz = np.array([1 if zd_cache[i]['predicted_attack'] else 0 for i in range(len(d_z))])

    rows = []
    for cls in sorted(pd.unique(labels)):
        mask = labels == cls
        n = int(mask.sum())
        rows.append({
            'attack_type': cls,
            'n_flows': n,
            'XGBoost_recall': round(float(xgb_pred_dz[mask].mean()), 4),
            'IsolationForest_recall': round(float(if_pred_dz[mask].mean()), 4),
            'LLM_recall (reused cached predictions)': round(float(llm_pred_dz[mask].mean()), 4),
        })
    return pd.DataFrame(rows).sort_values('n_flows', ascending=False).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────
def main():
    train_df, d_z, d_n, d_m = build_dm()

    ct = build_preprocessor(train_df)
    xgb_model = train_xgboost(train_df, ct)
    if_model = train_isolation_forest(train_df, ct)

    X_m = ct.transform(d_m[FEATURE_COLS])
    y_true = d_m['y_true'].values
    n_zero_day, n_normal = len(d_z), len(d_n)

    # XGBoost
    xgb_scores = xgb_model.predict_proba(X_m)[:, 1]
    xgb_pred = (xgb_scores >= 0.5).astype(int)

    # Isolation Forest: decision_function is HIGHER for inliers (normal),
    # so negate it -> higher = more anomalous = more attack-like.
    if_scores = -if_model.decision_function(X_m)
    if_pred = (if_model.predict(X_m) == -1).astype(int)  # -1 = outlier/anomaly

    # LLM
    llm_pred, llm_scores, zd_cache, dn_cache = get_llm_predictions_for_dm(d_z, d_n)

    metrics_rows = [
        compute_metrics('XGBoost', y_true, xgb_scores, xgb_pred, n_normal, n_zero_day),
        compute_metrics('IsolationForest', y_true, if_scores, if_pred, n_normal, n_zero_day),
        compute_metrics('LLM_agent', y_true, llm_scores, llm_pred, n_normal, n_zero_day),
    ]
    metrics_df = pd.DataFrame(metrics_rows)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = RESULTS_DIR / 'dm_metrics.csv'
    metrics_df.to_csv(metrics_path, index=False)

    # Per-class recall on D_Z (XGBoost + IF computed fresh on the D_Z slice of D_M; LLM reused)
    xgb_pred_dz = xgb_pred[:n_zero_day]
    if_pred_dz = if_pred[:n_zero_day]
    per_class_df = per_class_recall_table(d_z, xgb_pred_dz, if_pred_dz, zd_cache)
    per_class_path = RESULTS_DIR / 'dm_per_class_recall.csv'
    per_class_df.to_csv(per_class_path, index=False)

    print("\n" + "=" * 100)
    print("D_M MIXED-SET EVALUATION (D_Z zero-day attacks + D_N normal flows from KDDTest+)")
    print("=" * 100)
    print(metrics_df.to_string(index=False))
    print(f"\nSaved: {metrics_path.resolve()}")

    print("\n" + "=" * 100)
    print("PER-CLASS RECALL ON D_Z (17 zero-day attack types)")
    print("=" * 100)
    print(per_class_df.to_string(index=False))
    print(f"\nSaved: {per_class_path.resolve()}")

    note = (
        "\nNOTE on LLM AUROC/AUPRC: the zero-shot classifier's score is derived from its own\n"
        "top-label confidence (score if predicted attack, 1-score if predicted normal), not a\n"
        "calibrated continuous probability -- so its ROC/PR curve is coarser (fewer distinct\n"
        "threshold points) than XGBoost's. Still a mathematically valid, real computation from\n"
        "the model's own outputs, just a different shape -- worth a caption note, not a bug."
    )
    print(note)


if __name__ == '__main__':
    main()
