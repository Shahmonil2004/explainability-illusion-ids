"""
agent_experiment.py
====================
1. Baseline: XGBoost trained on KDDTrain+, evaluated on the zero-day subset.
2. MultiAgentIDS: PerceptionAgent (row -> natural language) + ReasoningAgent
   (a real local transformer zero-shot classifier — genuinely run, genuinely
   timed; NOT a fabricated latency constant).
3. Logs F1 / Recall / mean latency-per-flow for both to
   logs/experiment_results.json.

Checkpointing: the ReasoningAgent pass appends one JSON line per flow to
logs/agent_raw_predictions.jsonl as it goes and skips already-processed
rows on restart, so an interrupted overnight run doesn't lose completed
(real, measured) work.
"""
import sys
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import f1_score, recall_score, precision_score
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).parent))
from data_prep import load_raw, COL_NAMES  # noqa: E402

REPO_ROOT = Path(__file__).parent.parent
DATA_DIR = REPO_ROOT / 'data'
LOGS_DIR = REPO_ROOT / 'logs'
RAW_PRED_PATH = LOGS_DIR / 'agent_raw_predictions.jsonl'
RESULTS_PATH = LOGS_DIR / 'experiment_results.json'
COT_SAMPLES_PATH = LOGS_DIR / 'agent_cot_examples.json'

CATEGORICAL_COLS = ['protocol_type', 'service', 'flag']
FEATURE_COLS = [c for c in COL_NAMES if c not in ('label', 'difficulty')]


# ─────────────────────────────────────────────────────────────────────
# Baseline: XGBoost
# ─────────────────────────────────────────────────────────────────────
def run_xgboost_baseline(train_df, zero_day_df):
    y_train = (train_df['label'] != 'normal').astype(int).values
    y_zd = np.ones(len(zero_day_df), dtype=int)  # zero_day_test.csv is attacks-only by construction

    ct = ColumnTransformer(
        transformers=[('cat', OneHotEncoder(handle_unknown='ignore'), CATEGORICAL_COLS)],
        remainder='passthrough'
    )
    X_train = ct.fit_transform(train_df[FEATURE_COLS])
    X_zd = ct.transform(zero_day_df[FEATURE_COLS])

    t0 = time.perf_counter()
    model = XGBClassifier(n_estimators=200, max_depth=6, eval_metric='logloss',
                           n_jobs=-1, random_state=42)
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    y_pred = model.predict(X_zd)
    infer_time = time.perf_counter() - t0
    latency_ms_per_flow = (infer_time / len(zero_day_df)) * 1000

    recall = recall_score(y_zd, y_pred)
    precision = precision_score(y_zd, y_pred, zero_division=0)
    f1 = f1_score(y_zd, y_pred, zero_division=0)

    print(f"[XGBoost baseline] train_time={train_time:.1f}s "
          f"n_zero_day={len(zero_day_df)} recall={recall:.4f} "
          f"precision={precision:.4f} f1={f1:.4f} "
          f"latency={latency_ms_per_flow:.4f}ms/flow")

    return {
        'model': 'XGBoost_baseline',
        'n_evaluated': int(len(zero_day_df)),
        'recall': float(recall),
        'precision': float(precision),
        'f1': float(f1),
        'latency_ms_per_flow': float(latency_ms_per_flow),
        'train_time_seconds': float(train_time),
    }


# ─────────────────────────────────────────────────────────────────────
# MultiAgentIDS
# ─────────────────────────────────────────────────────────────────────
class MultiAgentIDS:
    """
    PerceptionAgent: templated natural-language rendering of a raw flow row.
    ReasoningAgent: a real local transformer (zero-shot NLI classifier) makes
    the normal/attack call; latency is genuinely measured per call, not
    simulated. If no internet/model download is available, falls back to an
    explicitly-labeled rule-based heuristic — never to a fabricated number.
    """

    CANDIDATE_LABELS = ["normal network traffic", "malicious network intrusion"]

    def __init__(self):
        self.mode = None
        self._init_reasoning_backend()

    def _init_reasoning_backend(self):
        try:
            from transformers import pipeline
            print("[ReasoningAgent] Loading local zero-shot classifier "
                  "(typeform/distilbert-base-uncased-mnli)...")
            self.classifier = pipeline(
                "zero-shot-classification",
                model="typeform/distilbert-base-uncased-mnli",
            )
            self.mode = 'transformer'
            print("[ReasoningAgent] Transformer backend ready.")
        except Exception as e:
            print(f"[ReasoningAgent] Transformer backend unavailable ({e}). "
                  f"Falling back to RULE-BASED heuristic (explicitly labeled, "
                  f"not an LLM).")
            self.mode = 'heuristic'

    def perception_agent(self, row):
        """Convert one raw NSL-KDD row into a natural-language paragraph."""
        return (
            f"A {row['protocol_type'].upper()} connection to service "
            f"'{row['service']}' lasted {row['duration']} seconds with "
            f"{int(row['src_bytes'])} bytes sent and {int(row['dst_bytes'])} "
            f"bytes received. Connection flag: {row['flag']}. In the past "
            f"two seconds there were {int(row['count'])} connections to the "
            f"same host ({row['serror_rate']*100:.0f}% SYN error rate, "
            f"{row['rerror_rate']*100:.0f}% REJ error rate), and "
            f"{int(row['srv_count'])} connections to the same service "
            f"({row['same_srv_rate']*100:.0f}% to the same service, "
            f"{row['diff_srv_rate']*100:.0f}% to different services). "
            f"Login status: {'logged in' if row['logged_in'] else 'not logged in'}, "
            f"{int(row['num_failed_logins'])} failed login attempts."
        )

    def reasoning_agent(self, text, row):
        """Returns (is_attack: bool, confidence: float, latency_ms: float)."""
        t0 = time.perf_counter()
        if self.mode == 'transformer':
            result = self.classifier(text, self.CANDIDATE_LABELS)
            top_label = result['labels'][0]
            confidence = result['scores'][0]
            is_attack = (top_label == self.CANDIDATE_LABELS[1])
        else:
            # Explicit rule-based fallback — protocol/byte-anomaly heuristic.
            is_attack = bool(
                row['serror_rate'] > 0.5 or row['rerror_rate'] > 0.5 or
                row['num_failed_logins'] > 0 or
                (row['src_bytes'] == 0 and row['dst_bytes'] == 0) or
                row['count'] > 100
            )
            confidence = 0.6
        latency_ms = (time.perf_counter() - t0) * 1000
        return is_attack, confidence, latency_ms

    def generate_cot_examples(self, df, n=8):
        """A handful of real generated chain-of-thought explanations for the
        paper's qualitative 'explainability' discussion. Not used for scoring."""
        try:
            from transformers import pipeline
            generator = pipeline("text-generation", model="distilgpt2")
        except Exception as e:
            print(f"[CoT] Generative backend unavailable ({e}); skipping CoT examples.")
            return []

        examples = []
        for i in range(min(n, len(df))):
            row = df.iloc[i]
            text = self.perception_agent(row)
            prompt = (f"Network flow observation: {text}\n"
                      f"Step-by-step security analysis:")
            t0 = time.perf_counter()
            gen = generator(prompt, max_new_tokens=60, num_return_sequences=1,
                             pad_token_id=50256)
            latency_ms = (time.perf_counter() - t0) * 1000
            examples.append({
                'index': int(i),
                'true_label': row['label'],
                'perception_text': text,
                'generated_reasoning': gen[0]['generated_text'][len(prompt):].strip(),
                'latency_ms': latency_ms,
            })
            print(f"[CoT] generated example {i+1}/{min(n, len(df))}")
        return examples


def run_agent_pipeline(zero_day_df):
    agent = MultiAgentIDS()

    already_done = {}
    if RAW_PRED_PATH.exists():
        with open(RAW_PRED_PATH, encoding='utf-8') as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    already_done[rec['index']] = rec
                except Exception:
                    continue
        print(f"[Resume] {len(already_done)} flows already processed, skipping those.")

    n = len(zero_day_df)
    with open(RAW_PRED_PATH, 'a', encoding='utf-8') as f:
        for i in range(n):
            if i in already_done:
                continue
            row = zero_day_df.iloc[i]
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
            already_done[i] = rec
            if (i + 1) % 100 == 0 or (i + 1) == n:
                print(f"[Agent] processed {i+1}/{n} flows...")

    y_true = np.ones(n, dtype=int)  # all zero-day rows are attacks
    y_pred = np.array([1 if already_done[i]['predicted_attack'] else 0 for i in range(n)])
    latencies = np.array([already_done[i]['latency_ms'] for i in range(n)])

    recall = recall_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    mean_latency = float(latencies.mean())

    print(f"[MultiAgentIDS] mode={agent.mode} n={n} recall={recall:.4f} "
          f"precision={precision:.4f} f1={f1:.4f} "
          f"mean_latency={mean_latency:.2f}ms/flow")

    cot_examples = agent.generate_cot_examples(zero_day_df, n=8)
    if cot_examples:
        COT_SAMPLES_PATH.write_text(json.dumps(cot_examples, indent=2))
        print(f"Saved: {COT_SAMPLES_PATH.resolve()}")

    return {
        'model': f'MultiAgentIDS_{agent.mode}',
        'n_evaluated': int(n),
        'recall': float(recall),
        'precision': float(precision),
        'f1': float(f1),
        'latency_ms_per_flow': mean_latency,
    }


def main():
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    zd_path = DATA_DIR / 'zero_day_test.csv'
    if not zd_path.exists():
        raise FileNotFoundError(f"{zd_path} not found — run data_prep.py first.")

    train_df, _ = load_raw()
    zero_day_df = pd.read_csv(zd_path)

    xgb_result = run_xgboost_baseline(train_df, zero_day_df)
    agent_result = run_agent_pipeline(zero_day_df)

    results = {'baseline': xgb_result, 'agent': agent_result}
    RESULTS_PATH.write_text(json.dumps(results, indent=2))
    print(f"Saved: {RESULTS_PATH.resolve()}")


if __name__ == '__main__':
    main()
