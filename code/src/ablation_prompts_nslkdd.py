"""
ablation_prompts_nslkdd.py
============================
Prompt-design ablation for this paper: does the LLM agent's poor D_M
performance change with the prompting strategy, or is it a property of
the reasoning step itself regardless of how it's asked?

Runs 4 prompt variants over the SAME 500-flow stratified NSL-KDD D_M
sample (seed=42), so results are directly comparable:
  P1 Zero-shot:   "Classify this network flow as malicious or benign.
                   Features: {features}"
  P2 CoT:         P1 + "Think step by step before answering."
  P3 Few-shot:    4 in-context examples (2 attack, 2 normal, drawn from
                  KDDTrain+, never from the eval sample) prepended to P1.
  P4 Structured:  features as a labelled table + a system prompt framing
                  the model as "a network security analyst".

LLM BACKEND NOTE (deviation from the original GPT-4o spec, by explicit
user instruction): uses Ollama (local) instead of a hosted API, since
this project has no OpenAI key or API integration anywhere. Of the
locally pulled models (llama3:latest 4.7GB, qwen2.5:7b 4.7GB, phi3:mini
2.2GB), llama3 failed with an OOM error ("model requires more system
memory (2.6 GiB) than is available (2.0 GiB)") on this machine -- it is
under heavy memory pressure right now (0.4GB free / 13.9GB total),
likely from another job running in the background. mistral
(the second choice) was never pulled and, at ~4.1GB, would
hit the same OOM. phi3:mini is the only locally available model that
actually runs on this machine right now; used here as the practical
substitute, confirmed working via a smoke test before committing to the
full run.

Each variant's raw outputs are cached to logs/ablation_<variant>_nslkdd.jsonl
(resumable, one JSON line per flow), exactly like the rest of this
project's LLM-eval scripts, since a 500 x 4 run can take hours on
CPU-bound local inference.
"""
import sys
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import ollama
from sklearn.metrics import roc_auc_score, f1_score

sys.path.insert(0, str(Path(__file__).parent))
from evaluate_dm import build_dm  # noqa: E402 - reuse the exact D_M construction, not a reimplementation

REPO_ROOT = Path(__file__).parent.parent
LOGS_DIR = REPO_ROOT / 'logs'
RESULTS_DIR = REPO_ROOT / 'results'

MODEL = 'phi3:mini'  # see module docstring: llama3/mistral OOM on this machine
SAMPLE_SIZE = 500
SAMPLE_SEED = 42
FEWSHOT_SEED = 0  # separate from SAMPLE_SEED so exemplar choice is independent of the eval sample
MAX_CONSECUTIVE_FAILURES = 5  # abort rather than silently filling a variant with fallback_default

TABLE_FEATURES = ['protocol_type', 'service', 'flag', 'duration', 'src_bytes',
                   'dst_bytes', 'count', 'srv_count', 'serror_rate', 'rerror_rate',
                   'same_srv_rate', 'diff_srv_rate', 'logged_in', 'num_failed_logins']


# ─────────────────────────────────────────────────────────────────────
# Row -> text rendering (same template as agent_experiment.py's
# PerceptionAgent, copied as a standalone function so we don't have to
# instantiate MultiAgentIDS and load its transformer reasoning backend,
# which this script doesn't use).
# ─────────────────────────────────────────────────────────────────────
def perception_text(row):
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


def feature_table(row):
    lines = [f"{col}: {row[col]}" for col in TABLE_FEATURES]
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────
# Few-shot exemplars (fixed, drawn from KDDTrain+, never from the D_M
# eval sample -- 2 attack + 2 normal).
# ─────────────────────────────────────────────────────────────────────
def build_fewshot_exemplars(train_df):
    rng = np.random.RandomState(FEWSHOT_SEED)
    attacks = train_df[train_df['label'] != 'normal']
    normals = train_df[train_df['label'] == 'normal']
    attack_rows = attacks.iloc[rng.choice(len(attacks), 2, replace=False)]
    normal_rows = normals.iloc[rng.choice(len(normals), 2, replace=False)]
    exemplars = []
    for _, row in attack_rows.iterrows():
        exemplars.append((perception_text(row), 'malicious'))
    for _, row in normal_rows.iterrows():
        exemplars.append((perception_text(row), 'benign'))
    rng.shuffle(exemplars)
    return exemplars


# ─────────────────────────────────────────────────────────────────────
# Prompt variants -> chat message lists
# ─────────────────────────────────────────────────────────────────────
def p1_messages(features_text):
    return [
        {'role': 'system', 'content': (
            'You are a network flow classifier. Respond with ONLY a JSON '
            'object: {"label": "malicious" or "benign", "confidence": a '
            'number from 0 to 1}. No other text.')},
        {'role': 'user', 'content': (
            f'Classify this network flow as malicious or benign. '
            f'Features: {features_text}')},
    ]


def p2_messages(features_text):
    return [
        {'role': 'system', 'content': 'You are a network intrusion detection classifier. Be concise.'},
        {'role': 'user', 'content': (
            f'Classify this network flow as malicious or benign. '
            f'Features: {features_text} Think step by step before answering '
            f'(max 4 short steps), then end with a final line exactly in the '
            f'form: FINAL: {{"label": "malicious" or "benign", "confidence": 0-1}}')},
    ]


def p3_messages(features_text, exemplars):
    msgs = [
        {'role': 'system', 'content': (
            'You are a network flow classifier. Respond with ONLY a JSON '
            'object: {"label": "malicious" or "benign", "confidence": a '
            'number from 0 to 1}. No other text.')},
    ]
    for ex_text, ex_label in exemplars:
        msgs.append({'role': 'user', 'content': (
            f'Classify this network flow as malicious or benign. Features: {ex_text}')})
        msgs.append({'role': 'assistant', 'content': json.dumps({'label': ex_label, 'confidence': 0.95})})
    msgs.append({'role': 'user', 'content': (
        f'Classify this network flow as malicious or benign. Features: {features_text}')})
    return msgs


def p4_messages(table_text):
    return [
        {'role': 'system', 'content': (
            'You are a network security analyst reviewing flow telemetry. '
            'Respond with ONLY a JSON object: {"label": "malicious" or '
            '"benign", "confidence": a number from 0 to 1}. No other text.')},
        {'role': 'user', 'content': (
            f'Classify the following network flow as malicious or benign.\n\n'
            f'Flow features:\n{table_text}')},
    ]


VARIANTS = {
    'P1_zero_shot': {'build': lambda row, exemplars: p1_messages(perception_text(row)),
                      'format_json': True, 'num_predict': 60},
    'P2_cot':       {'build': lambda row, exemplars: p2_messages(perception_text(row)),
                      'format_json': False, 'num_predict': 300},
    'P3_few_shot':  {'build': lambda row, exemplars: p3_messages(perception_text(row), exemplars),
                      'format_json': True, 'num_predict': 60},
    'P4_structured': {'build': lambda row, exemplars: p4_messages(feature_table(row)),
                       'format_json': True, 'num_predict': 60},
}


# ─────────────────────────────────────────────────────────────────────
# Response parsing: robust to the model not perfectly following the
# requested format (observed in smoke-testing) -- never crashes the run,
# falls back to a logged default instead.
# ─────────────────────────────────────────────────────────────────────
LABEL_CONF_RE = re.compile(r'\{[^{}]*"label"[^{}]*\}')


def parse_response(content):
    # 1. Look for an explicit JSON object anywhere in the text (handles
    #    P2's "FINAL: {...}" suffix and plain-JSON P1/P3/P4 responses).
    m = LABEL_CONF_RE.search(content)
    if m:
        try:
            obj = json.loads(m.group(0))
            label = str(obj.get('label', '')).strip().lower()
            conf = float(obj.get('confidence', 0.5))
            if label in ('malicious', 'benign'):
                return (1 if label == 'malicious' else 0), max(0.0, min(1.0, conf)), 'parsed_json'
        except Exception:
            pass
    # 2. Fallback: keyword search in the raw text.
    text_lower = content.lower()
    has_mal = 'malicious' in text_lower
    has_ben = 'benign' in text_lower
    if has_mal and not has_ben:
        return 1, 0.6, 'fallback_keyword'
    if has_ben and not has_mal:
        return 0, 0.6, 'fallback_keyword'
    # 3. Total parse failure -- log and default to a non-informative guess.
    return 0, 0.5, 'fallback_default'


def call_llm(messages, format_json, num_predict):
    kwargs = {'model': MODEL, 'messages': messages,
              'options': {'num_predict': num_predict, 'temperature': 0}}
    if format_json:
        kwargs['format'] = 'json'
    t0 = time.perf_counter()
    resp = ollama.chat(**kwargs)
    latency_ms = (time.perf_counter() - t0) * 1000
    return resp['message']['content'], latency_ms


# ─────────────────────────────────────────────────────────────────────
# Sampling
# ─────────────────────────────────────────────────────────────────────
def stratified_sample(d_m, n=SAMPLE_SIZE, seed=SAMPLE_SEED):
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


# ─────────────────────────────────────────────────────────────────────
def run_variant(variant_name, spec, sample_df, exemplars):
    cache_path = LOGS_DIR / f'ablation_{variant_name}_nslkdd.jsonl'
    cache = {}
    if cache_path.exists():
        with open(cache_path, encoding='utf-8') as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    cache[rec['index']] = rec
                except Exception:
                    continue
        print(f"[{variant_name}] Resuming: {len(cache)}/{len(sample_df)} already cached.")

    n = len(sample_df)
    consecutive_failures = 0
    with open(cache_path, 'a', encoding='utf-8') as f:
        for i in range(n):
            if i in cache:
                continue
            row = sample_df.iloc[i]
            messages = spec['build'](row, exemplars)
            try:
                content, latency_ms = call_llm(messages, spec['format_json'], spec['num_predict'])
                pred, conf, parse_mode = parse_response(content)
                consecutive_failures = 0
            except Exception as e:
                time.sleep(2)
                try:
                    content, latency_ms = call_llm(messages, spec['format_json'], spec['num_predict'])
                    pred, conf, parse_mode = parse_response(content)
                    consecutive_failures = 0
                except Exception as e2:
                    consecutive_failures += 1
                    print(f"  [{variant_name}] WARNING: call failed on index {i} after one retry "
                          f"({e2}); logging as fallback_default and continuing "
                          f"(consecutive_failures={consecutive_failures}).")
                    content, latency_ms, pred, conf, parse_mode = '', 0.0, 0, 0.5, 'call_failed'
                    if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                        print(f"CRITICAL: {consecutive_failures} consecutive call failures in "
                              f"{variant_name} -- backend (Ollama) is almost certainly down. "
                              f"Aborting run rather than filling the rest of this variant with "
                              f"fallback_default placeholders.")
                        sys.exit(1)
            rec = {
                'index': i, 'y_true': int(row['y_true']), 'predicted_attack': bool(pred),
                'confidence': conf, 'parse_mode': parse_mode, 'latency_ms': latency_ms,
                'raw_response': content,
            }
            f.write(json.dumps(rec) + '\n')
            f.flush()
            cache[i] = rec
            if (i + 1) % 25 == 0 or (i + 1) == n:
                print(f"  [{variant_name}] {i+1}/{n} processed...")

    y_true = np.array([cache[i]['y_true'] for i in range(n)])
    y_pred = np.array([1 if cache[i]['predicted_attack'] else 0 for i in range(n)])
    scores = np.array([cache[i]['confidence'] if cache[i]['predicted_attack']
                        else 1 - cache[i]['confidence'] for i in range(n)])
    n_fallback = sum(1 for i in range(n) if cache[i]['parse_mode'] != 'parsed_json')
    mean_latency = float(np.mean([cache[i]['latency_ms'] for i in range(n)]))

    try:
        auroc = float(roc_auc_score(y_true, scores))
    except Exception:
        auroc = float('nan')
    macro_f1 = float(f1_score(y_true, y_pred, average='macro', zero_division=0))

    print(f"[{variant_name}] AUROC={auroc:.4f}  macro-F1={macro_f1:.4f}  "
          f"n_fallback_parse={n_fallback}/{n}  mean_latency={mean_latency:.0f}ms")

    return {
        'variant': variant_name, 'n_evaluated': n,
        'AUROC': round(auroc, 6), 'macro_F1': round(macro_f1, 6),
        'n_fallback_parse': n_fallback, 'mean_latency_ms': round(mean_latency, 2),
    }


def main():
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df, d_z, d_n, d_m = build_dm()
    sample_df = stratified_sample(d_m)
    print(f"\nStratified D_M sample: n={len(sample_df)}, "
          f"attack_fraction={sample_df['y_true'].mean():.3f} "
          f"(n_attack={int(sample_df['y_true'].sum())}, "
          f"n_normal={int((sample_df['y_true']==0).sum())})")

    exemplars = build_fewshot_exemplars(train_df)
    print(f"Few-shot exemplars (from KDDTrain+, not the eval sample): "
          f"{[lbl for _, lbl in exemplars]}")

    results = []
    for variant_name, spec in VARIANTS.items():
        print(f"\n{'='*80}\nRunning {variant_name}\n{'='*80}")
        results.append(run_variant(variant_name, spec, sample_df, exemplars))

    results_df = pd.DataFrame(results)
    out_path = RESULTS_DIR / 'ablation_nslkdd.csv'
    results_df.to_csv(out_path, index=False)

    print("\n" + "=" * 80)
    print(f"PROMPT ABLATION RESULTS -- NSL-KDD D_M, n={len(sample_df)}, model={MODEL}")
    print("=" * 80)
    print(results_df.to_string(index=False))
    print(f"\nSaved: {out_path.resolve()}")


if __name__ == '__main__':
    main()
