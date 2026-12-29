"""
evaluate_dm_unswnb15.py
========================
Cross-category generalization evaluation on UNSW-NB15 for this paper,
a counterpart to evaluate_dm.py (NSL-KDD).

IMPORTANT METHODOLOGICAL NOTE (read before citing this as "zero-day"):
UNSW-NB15's official train/test split is a standard stratified random
split, NOT an engineered novel-attack holdout like NSL-KDD's. Verified
empirically before writing this script: every attack_cat value present
in the test set is also present in the training set (zero-day set
D_Z = test_cats - train_cats is EMPTY). So unlike NSL-KDD, this dataset
cannot support a genuine zero-day evaluation under its official split.

Per explicit user decision, this script instead evaluates
"cross-category generalization": ALL test-set attacks (D_A, every known
category) mixed with test-set normals (D_N) -- D_M = D_A u D_N, which for
UNSW-NB15 is simply the full official test set (82,332 rows). Models are
trained on the FULL official training set (175,341 rows), exactly as
originally specified. This tests ordinary generalization to held-out
instances of KNOWN categories, not generalization to unseen attack
types -- the two are not the same claim, and this file never calls it
zero-day.

Data source: Mireu-Lab/unsw-nb15 (HuggingFace), already cached locally
(no download needed). The HF delivery has train/test reversed relative
to the official UNSW-NB15 split (ds['train']=82,332 rows,
ds['test']=175,341 rows); this script swaps them back.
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

REPO_ROOT = Path(__file__).parent.parent
RESULTS_DIR = REPO_ROOT / 'results'
LOGS_DIR = REPO_ROOT / 'logs'
CKPT_DIR = REPO_ROOT / 'checkpoints'

XGB_CKPT_PATH = CKPT_DIR / 'xgboost_unswnb15_seed42.json'
IFOREST_CKPT_PATH = CKPT_DIR / 'isolation_forest_unswnb15_seed42.joblib'
PREPROCESSOR_CKPT_PATH = CKPT_DIR / 'feature_preprocessor_unswnb15.joblib'
LLM_PRED_CACHE = LOGS_DIR / 'agent_predictions_unswnb15_sample.jsonl'

CATEGORICAL_COLS = ['proto', 'service', 'state']
DROP_COLS = ['id', 'attack_cat', 'label']
SEEDS = [42, 123, 456]
FPR_TARGET = 0.01
LLM_SAMPLE_SIZE = 500
LLM_FULL_DM_EST_HOURS = (82332 * 101.42273426695417 / 1000) / 3600  # ~2.32h, informational


# ─────────────────────────────────────────────────────────────────────
# Data loading (with the swap correction)
# ─────────────────────────────────────────────────────────────────────
def _read_hf_arrow(path):
    """Read a HuggingFace-cached .arrow file directly via pyarrow, with no
    dependency on the `datasets` library. Installing `datasets` pulls in
    huggingface-hub>=2.0, which conflicts with this project's
    transformers==5.16.1 (needs huggingface-hub<2.0) and breaks the LLM
    agent -- confirmed by actually breaking it and having to fix it.
    pyarrow is already a pandas dependency, so this adds nothing new."""
    import pyarrow as pa
    with pa.memory_map(str(path), 'r') as source:
        table = pa.ipc.open_stream(source).read_all()
    return table.to_pandas()


def load_unswnb15():
    cache_root = (Path.home() / '.cache' / 'huggingface' / 'datasets'
                  / 'Mireu-Lab___unsw-nb15')
    train_arrow = list(cache_root.rglob('unsw-nb15-train.arrow'))
    test_arrow = list(cache_root.rglob('unsw-nb15-test.arrow'))
    if not train_arrow or not test_arrow:
        raise FileNotFoundError(
            f"Could not find cached unsw-nb15-{{train,test}}.arrow under {cache_root}. "
            f"Run `datasets.load_dataset('Mireu-Lab/unsw-nb15')` once from an "
            f"environment where `datasets` is installed to populate the cache "
            f"(do not install `datasets` into this project's venv -- see docstring above).")

    hf_train = _read_hf_arrow(train_arrow[0])  # HF's "train" split, 82,332 rows
    hf_test = _read_hf_arrow(test_arrow[0])    # HF's "test" split, 175,341 rows
    # HF delivers train/test reversed relative to the official split;
    # so swap the two back.
    train_df = hf_test.reset_index(drop=True)
    test_df = hf_train.reset_index(drop=True)
    print(f"Loaded (post train/test-swap correction): "
          f"train={train_df.shape}, test={test_df.shape}")
    return train_df, test_df


def build_dm(train_df, test_df):
    train_cats = set(train_df['attack_cat'].unique()) - {'Normal'}
    test_cats = set(test_df['attack_cat'].unique()) - {'Normal'}
    novel_cats = test_cats - train_cats
    print(f"Attack categories in train: {sorted(train_cats)}")
    print(f"Attack categories in test:  {sorted(test_cats)}")
    print(f"Categories in test but absent from train (true zero-day set): "
          f"{novel_cats if novel_cats else '(empty -- confirmed, see module docstring)'}")

    d_a = test_df[test_df['label'] == 1].reset_index(drop=True).copy()
    d_n = test_df[test_df['label'] == 0].reset_index(drop=True).copy()
    d_a['y_true'] = 1
    d_n['y_true'] = 0
    d_m = pd.concat([d_a, d_n], ignore_index=True)

    print(f"D_A (all test-set attacks, every known category): {len(d_a)}")
    print(f"D_N (test-set normal flows): {len(d_n)}")
    print(f"D_M = D_A u D_N: {len(d_m)}  (== full official test set, by construction)")
    return d_a, d_n, d_m


# ─────────────────────────────────────────────────────────────────────
# Preprocessor + models
# ─────────────────────────────────────────────────────────────────────
def feature_cols(df):
    return [c for c in df.columns if c not in DROP_COLS and c not in ('y_true', 'source')]


def build_preprocessor(train_df, feat_cols):
    ct = ColumnTransformer(
        transformers=[('cat', OneHotEncoder(handle_unknown='ignore'), CATEGORICAL_COLS)],
        remainder='passthrough'
    )
    ct.fit(train_df[feat_cols])
    joblib.dump(ct, PREPROCESSOR_CKPT_PATH)
    print(f"Saved: {PREPROCESSOR_CKPT_PATH.resolve()}")
    return ct


def train_xgboost(X_train, y_train, seed):
    t0 = time.perf_counter()
    model = XGBClassifier(n_estimators=200, max_depth=6, eval_metric='logloss',
                           n_jobs=-1, random_state=seed)
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0
    if seed == 42:
        model.save_model(str(XGB_CKPT_PATH))
        print(f"[XGBoost seed=42] trained (train_time={train_time:.1f}s) and saved: "
              f"{XGB_CKPT_PATH.resolve()}")
    else:
        print(f"[XGBoost seed={seed}] trained (train_time={train_time:.1f}s)")
    return model


def train_isolation_forest(X_normal, seed):
    t0 = time.perf_counter()
    model = IsolationForest(n_estimators=100, contamination='auto',
                             random_state=seed, n_jobs=-1)
    model.fit(X_normal)
    train_time = time.perf_counter() - t0
    n_rows = X_normal.shape[0]  # X_normal is a sparse matrix (OneHotEncoder output); len() is ambiguous on it
    if seed == 42:
        joblib.dump(model, IFOREST_CKPT_PATH)
        print(f"[IsolationForest seed=42] trained on {n_rows} normal-only rows "
              f"(train_time={train_time:.1f}s) and saved: {IFOREST_CKPT_PATH.resolve()}")
    else:
        print(f"[IsolationForest seed={seed}] trained on {n_rows} normal-only rows "
              f"(train_time={train_time:.1f}s)")
    return model


# ─────────────────────────────────────────────────────────────────────
# LLM agent: UNSW-NB15-specific Perception Agent (NSL-KDD's template does
# not apply -- entirely different columns) + the same real zero-shot
# Reasoning Agent model used throughout this paper.
# ─────────────────────────────────────────────────────────────────────
CANDIDATE_LABELS = ["normal network traffic", "malicious network intrusion"]


def unsw_perception_agent(row):
    return (
        f"A {str(row['proto']).upper()} connection using service "
        f"'{row['service']}' (state: {row['state']}) lasted "
        f"{row['dur']:.3f} seconds, with {int(row['sbytes'])} bytes sent "
        f"and {int(row['dbytes'])} bytes received. Source TTL was "
        f"{int(row['sttl'])}, destination TTL was {int(row['dttl'])}. "
        f"There were {int(row['ct_srv_src'])} connections to the same "
        f"service from this source, and {int(row['ct_dst_ltm'])} "
        f"connections to the same destination in recent history. "
        f"TCP round-trip time was {row['tcprtt']:.4f} seconds with "
        f"{row['synack']:.4f}s SYN-ACK delay."
    )


def unsw_heuristic_fallback(row):
    return bool(
        row['sttl'] <= 0 or row['dttl'] <= 0 or
        (row['sbytes'] == 0 and row['dbytes'] == 0) or
        row['ct_dst_ltm'] > 50 or row['tcprtt'] > 1.0
    )


class UnswReasoningAgent:
    def __init__(self):
        self.mode = None
        try:
            from transformers import pipeline
            print("[ReasoningAgent] Loading local zero-shot classifier "
                  "(typeform/distilbert-base-uncased-mnli)...")
            self.classifier = pipeline("zero-shot-classification",
                                        model="typeform/distilbert-base-uncased-mnli")
            self.mode = 'transformer'
            print("[ReasoningAgent] Transformer backend ready.")
        except Exception as e:
            print(f"[ReasoningAgent] Transformer backend unavailable ({e}). "
                  f"Falling back to RULE-BASED heuristic (explicitly labeled, not an LLM).")
            self.mode = 'heuristic'

    def classify(self, text, row):
        t0 = time.perf_counter()
        if self.mode == 'transformer':
            result = self.classifier(text, CANDIDATE_LABELS)
            is_attack = (result['labels'][0] == CANDIDATE_LABELS[1])
            confidence = result['scores'][0]
        else:
            is_attack = unsw_heuristic_fallback(row)
            confidence = 0.6
        latency_ms = (time.perf_counter() - t0) * 1000
        return is_attack, confidence, latency_ms


def stratified_sample(d_m, n=LLM_SAMPLE_SIZE, seed=42):
    """Stratified by y_true (attack/normal), roughly proportional to D_M's
    real class balance, so the LLM sample reflects the true mixed-traffic
    composition rather than an artificially balanced one."""
    rng = np.random.RandomState(seed)
    attack_frac = d_m['y_true'].mean()
    n_attack = int(round(n * attack_frac))
    n_normal = n - n_attack
    attack_idx = d_m.index[d_m['y_true'] == 1]
    normal_idx = d_m.index[d_m['y_true'] == 0]
    sampled = np.concatenate([
        rng.choice(attack_idx, min(n_attack, len(attack_idx)), replace=False),
        rng.choice(normal_idx, min(n_normal, len(normal_idx)), replace=False),
    ])
    rng.shuffle(sampled)
    return d_m.loc[sampled].reset_index(drop=True)


def run_llm_on_sample(d_m_sample):
    print(f"\n[LLM] Full D_M ({d_m_sample.attrs.get('full_n', '?')}) would take an "
          f"estimated {LLM_FULL_DM_EST_HOURS:.2f}h -- exceeds the 2h budget, "
          f"so evaluating on a stratified {len(d_m_sample)}-flow sample instead "
          f"(class balance preserved: {d_m_sample['y_true'].mean():.3f} attack fraction).")

    agent = UnswReasoningAgent()
    cache = {}
    if LLM_PRED_CACHE.exists():
        with open(LLM_PRED_CACHE, encoding='utf-8') as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    cache[rec['index']] = rec
                except Exception:
                    continue
        print(f"[Resume] {len(cache)} sample flows already cached, skipping those.")

    n = len(d_m_sample)
    with open(LLM_PRED_CACHE, 'a', encoding='utf-8') as f:
        for i in range(n):
            if i in cache:
                continue
            row = d_m_sample.iloc[i]
            text = unsw_perception_agent(row)
            is_attack, confidence, latency_ms = agent.classify(text, row)
            rec = {
                'index': i, 'y_true': int(row['y_true']),
                'attack_cat': row['attack_cat'],
                'predicted_attack': bool(is_attack),
                'confidence': float(confidence), 'latency_ms': float(latency_ms),
                'mode': agent.mode,
            }
            f.write(json.dumps(rec) + '\n')
            f.flush()
            cache[i] = rec
            if (i + 1) % 100 == 0 or (i + 1) == n:
                print(f"[LLM] processed {i+1}/{n} sample flows...")

    y_true = np.array([cache[i]['y_true'] for i in range(n)])
    y_pred = np.array([1 if cache[i]['predicted_attack'] else 0 for i in range(n)])
    scores = np.array([cache[i]['confidence'] if cache[i]['predicted_attack']
                        else 1 - cache[i]['confidence'] for i in range(n)])
    return y_true, y_pred, scores, cache


# ─────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────
def compute_metrics(model_name, y_true, scores, y_pred_default, n_evaluated, n_normal, n_attack):
    fpr_default = float((y_pred_default[y_true == 0] == 1).mean()) if n_normal > 0 else float('nan')
    try:
        auroc = float(roc_auc_score(y_true, scores))
        auprc = float(average_precision_score(y_true, scores))
        fpr_curve, tpr_curve, _ = roc_curve(y_true, scores)
        idx = max(int(np.searchsorted(fpr_curve, FPR_TARGET, side='right')) - 1, 0)
        recall_at_fpr1 = float(tpr_curve[idx])
    except Exception as e:
        print(f"  [{model_name}] WARNING: ROC/PR computation failed ({e})")
        auroc = auprc = recall_at_fpr1 = float('nan')
    return {
        'model': model_name, 'n_evaluated': int(n_evaluated),
        'n_normal': int(n_normal), 'n_attack': int(n_attack),
        'FPR_default_threshold': round(fpr_default, 6),
        'AUROC': round(auroc, 6), 'AUPRC': round(auprc, 6),
        f'Recall_at_FPR_{int(FPR_TARGET*100)}pct': round(recall_at_fpr1, 6),
    }


def summarize_seeds(rows, model_name):
    df = pd.DataFrame(rows)
    out = {'model': model_name, 'n_seeds': len(df)}
    for col in ['AUROC', 'AUPRC', f'Recall_at_FPR_{int(FPR_TARGET*100)}pct', 'FPR_default_threshold']:
        out[f'{col}_mean'] = df[col].mean()
        out[f'{col}_std'] = df[col].std(ddof=1) if len(df) > 1 else 0.0
    out['n_evaluated'] = int(df['n_evaluated'].iloc[0])
    out['n_normal'] = int(df['n_normal'].iloc[0])
    out['n_attack'] = int(df['n_attack'].iloc[0])
    return out


def per_class_recall_table(d_a, xgb_pred, if_pred, llm_cache=None, llm_d_a_cats=None):
    cats = d_a['attack_cat'].values
    rows = []
    for cat in sorted(pd.unique(cats)):
        mask = cats == cat
        n = int(mask.sum())
        row = {
            'attack_cat': cat, 'n_flows': n,
            'XGBoost_recall': round(float(xgb_pred[mask].mean()), 4),
            'IsolationForest_recall': round(float(if_pred[mask].mean()), 4),
        }
        if llm_cache is not None:
            # LLM ran on a sample; compute recall only over sampled rows of this category
            llm_mask_idx = [i for i, c in enumerate(llm_d_a_cats) if c == cat]
            if llm_mask_idx:
                rec = np.mean([1 if llm_cache[i]['predicted_attack'] else 0 for i in llm_mask_idx])
                row['LLM_recall'] = round(float(rec), 4)
            else:
                row['LLM_recall'] = float('nan')
            row['LLM_n_sampled'] = len(llm_mask_idx)
        rows.append(row)
    return pd.DataFrame(rows).sort_values('n_flows', ascending=False).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────
def main():
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    train_df, test_df = load_unswnb15()
    d_a, d_n, d_m = build_dm(train_df, test_df)

    feats = feature_cols(train_df)
    print(f"\nFeature columns ({len(feats)}): {feats}")

    ct = build_preprocessor(train_df, feats)
    X_train_full = ct.transform(train_df[feats])
    y_train_full = train_df['label'].values
    X_normal_train = ct.transform(train_df.loc[train_df['label'] == 0, feats])
    X_m = ct.transform(d_m[feats])
    y_true_m = d_m['y_true'].values
    n_normal, n_attack = len(d_n), len(d_a)

    print(f"\nTraining XGBoost and Isolation Forest across seeds {SEEDS}...")
    xgb_rows, if_rows = [], []
    xgb_model_s42 = if_model_s42 = None
    for seed in SEEDS:
        xgb_model = train_xgboost(X_train_full, y_train_full, seed)
        if_model = train_isolation_forest(X_normal_train, seed)
        if seed == 42:
            xgb_model_s42, if_model_s42 = xgb_model, if_model

        xgb_scores = xgb_model.predict_proba(X_m)[:, 1]
        xgb_pred = (xgb_scores >= 0.5).astype(int)
        xgb_rows.append(compute_metrics('XGBoost', y_true_m, xgb_scores, xgb_pred,
                                         len(d_m), n_normal, n_attack))

        if_scores = -if_model.decision_function(X_m)
        if_pred = (if_model.predict(X_m) == -1).astype(int)
        if_rows.append(compute_metrics('IsolationForest', y_true_m, if_scores, if_pred,
                                        len(d_m), n_normal, n_attack))

        print(f"  seed={seed}: XGBoost AUROC={xgb_rows[-1]['AUROC']:.4f}  "
              f"IF AUROC={if_rows[-1]['AUROC']:.4f}")

    xgb_summary = summarize_seeds(xgb_rows, 'XGBoost')
    if_summary = summarize_seeds(if_rows, 'IsolationForest')

    # Final seed=42 predictions on the full D_M, for the per-class table
    xgb_pred_full = (xgb_model_s42.predict_proba(X_m)[:, 1] >= 0.5).astype(int)
    if_pred_full = (if_model_s42.predict(X_m) == -1).astype(int)
    xgb_pred_on_da = xgb_pred_full[:n_attack]
    if_pred_on_da = if_pred_full[:n_attack]

    d_m_sample = stratified_sample(d_m, n=LLM_SAMPLE_SIZE, seed=42)
    d_m_sample.attrs['full_n'] = str(len(d_m))
    llm_y_true, llm_y_pred, llm_scores, llm_cache = run_llm_on_sample(d_m_sample)
    llm_metrics = compute_metrics('LLM_agent', llm_y_true, llm_scores, llm_y_pred,
                                   len(d_m_sample),
                                   int((llm_y_true == 0).sum()), int((llm_y_true == 1).sum()))
    llm_summary = {
        'model': 'LLM_agent', 'n_seeds': 1,
        'AUROC_mean': llm_metrics['AUROC'], 'AUROC_std': 0.0,
        'AUPRC_mean': llm_metrics['AUPRC'], 'AUPRC_std': 0.0,
        f'Recall_at_FPR_{int(FPR_TARGET*100)}pct_mean': llm_metrics[f'Recall_at_FPR_{int(FPR_TARGET*100)}pct'],
        f'Recall_at_FPR_{int(FPR_TARGET*100)}pct_std': 0.0,
        'FPR_default_threshold_mean': llm_metrics['FPR_default_threshold'],
        'FPR_default_threshold_std': 0.0,
        'n_evaluated': llm_metrics['n_evaluated'],
        'n_normal': llm_metrics['n_normal'], 'n_attack': llm_metrics['n_attack'],
    }

    summary_df = pd.DataFrame([xgb_summary, if_summary, llm_summary])
    metrics_path = RESULTS_DIR / 'dm_metrics_unswnb15.csv'
    summary_df.to_csv(metrics_path, index=False)

    # LLM per-class recall uses only the sampled attack rows
    llm_sample_d_a = d_m_sample[d_m_sample['y_true'] == 1]
    llm_d_a_cats = list(llm_sample_d_a['attack_cat'].values)
    llm_cache_reindexed = {i: llm_cache[orig_i] for i, orig_i in
                            enumerate([idx for idx in range(len(d_m_sample))
                                       if d_m_sample.iloc[idx]['y_true'] == 1])}
    per_class_df = per_class_recall_table(d_a, xgb_pred_on_da, if_pred_on_da,
                                           llm_cache_reindexed, llm_d_a_cats)
    per_class_path = RESULTS_DIR / 'dm_per_class_recall_unswnb15.csv'
    per_class_df.to_csv(per_class_path, index=False)

    print("\n" + "=" * 100)
    print("UNSW-NB15 D_M EVALUATION -- CROSS-CATEGORY GENERALIZATION (NOT zero-day: "
          "see module docstring)")
    print(f"D_M = full official test set ({len(d_m)} flows = {n_attack} attacks "
          f"across {d_a['attack_cat'].nunique()} known categories + {n_normal} normal)")
    print(f"LLM evaluated on a stratified {LLM_SAMPLE_SIZE}-flow sample "
          f"(full D_M estimated at {LLM_FULL_DM_EST_HOURS:.2f}h, exceeds 2h budget)")
    print("=" * 100)
    pd.set_option('display.width', 160)
    print(summary_df.round(4).to_string(index=False))
    print(f"\nSaved: {metrics_path.resolve()}")

    print("\n" + "=" * 100)
    print("PER-CLASS RECALL (9 known UNSW-NB15 attack categories)")
    print("=" * 100)
    print(per_class_df.to_string(index=False))
    print(f"\nSaved: {per_class_path.resolve()}")


if __name__ == '__main__':
    main()
