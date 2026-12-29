"""
benchmark_llm_latency.py
===========================
Live re-benchmark of the LLM agent's single-flow latency (real Perception
Agent + Reasoning Agent pipeline, not the cached logs), under the same
session/thread conditions as benchmark_xgb_latency.py, per the v7 latency
re-benchmark protocol: torch threads fixed to 1 and recorded, first 20
calls excluded as warmup, at least 300 timed single-flow calls, every raw
timing saved to results/latency_llm_raw_<run_tag>.csv.

Run with: python src/benchmark_llm_latency.py <run_tag>
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
from evaluate_dm import build_dm
from agent_experiment import MultiAgentIDS

REPO_ROOT = Path(__file__).parent.parent
RESULTS_DIR = REPO_ROOT / 'results'
LOGS_DIR = REPO_ROOT / 'logs'

N_WARMUP = 20
N_TIMED = 300
MASTER_SEED = 42


def main():
    run_tag = sys.argv[1] if len(sys.argv) > 1 else 'run1'
    print(f"=== LLM agent latency benchmark: {run_tag} ===")

    torch.set_num_threads(1)
    print(f"torch.set_num_threads(1) -> torch.get_num_threads() = {torch.get_num_threads()}")

    train_df, d_z, d_n, d_m = build_dm()

    agent = MultiAgentIDS()
    print(f"Reasoning Agent mode: {agent.mode}")
    if agent.mode != 'transformer':
        print("ABORT: reasoning agent did not load the real transformer "
              "backend -- refusing to report a heuristic-fallback timing "
              "as if it were the LLM's latency.")
        sys.exit(1)

    rng = np.random.default_rng(MASTER_SEED if run_tag == 'run1' else MASTER_SEED + 1000)
    n_rows = len(d_m)
    idx_all = rng.integers(0, n_rows, size=N_WARMUP + N_TIMED)

    rows = []
    for j, i in enumerate(idx_all):
        row = d_m.iloc[int(i)]
        t0 = time.perf_counter()
        text = agent.perception_agent(row)
        is_attack, confidence, _reasoning_internal_ms = agent.reasoning_agent(text, row)
        total_ms = (time.perf_counter() - t0) * 1000
        phase = 'warmup' if j < N_WARMUP else 'timed'
        rows.append({'run_tag': run_tag, 'call_index': j, 'phase': phase,
                      'row_index': int(i), 'latency_ms': total_ms,
                      'predicted_attack': bool(is_attack), 'confidence': float(confidence)})
        if (j + 1) % 50 == 0:
            print(f"  [{j+1}/{N_WARMUP + N_TIMED}] ({phase})")

    df = pd.DataFrame(rows)
    out_path = RESULTS_DIR / f'latency_llm_raw_{run_tag}.csv'
    df.to_csv(out_path, index=False)
    print(f"Saved: {out_path.resolve()}  (n={len(df)}, {N_WARMUP} warmup + {N_TIMED} timed)")

    timed = df[df['phase'] == 'timed']['latency_ms'].values
    mean_ms = float(timed.mean())
    median_ms = float(np.median(timed))
    p5, p95 = float(np.percentile(timed, 5)), float(np.percentile(timed, 95))
    print(f"\nLLM agent live re-benchmark summary ({run_tag}, n={len(timed)} timed calls):")
    print(f"  mean={mean_ms:.6f} ms   median={median_ms:.6f} ms   p5-p95={p5:.4f}-{p95:.4f} ms")

    # Compare against the older logged production-run values
    import json
    def load_latencies(path):
        vals = []
        with open(path, encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    vals.append(json.loads(line)['latency_ms'])
        return vals
    old_all = np.array(load_latencies(LOGS_DIR / 'agent_raw_predictions.jsonl') +
                        load_latencies(LOGS_DIR / 'agent_normal_predictions.jsonl'))
    old_mean, old_median = float(old_all.mean()), float(np.median(old_all))
    print(f"\nOlder logged production-run values (n={len(old_all)}, from the original "
          f"13,461-flow D_M evaluation): mean={old_mean:.6f} ms  median={old_median:.6f} ms")
    print(f"Difference (this benchmark mean - older mean) = {mean_ms - old_mean:+.4f} ms "
          f"({100*(mean_ms-old_mean)/old_mean:+.2f}%)")

    summary = pd.DataFrame([
        {'run_tag': run_tag, 'metric': 'live_mean_ms', 'value': mean_ms},
        {'run_tag': run_tag, 'metric': 'live_median_ms', 'value': median_ms},
        {'run_tag': run_tag, 'metric': 'live_p5_ms', 'value': p5},
        {'run_tag': run_tag, 'metric': 'live_p95_ms', 'value': p95},
        {'run_tag': run_tag, 'metric': 'older_logged_mean_ms', 'value': old_mean},
        {'run_tag': run_tag, 'metric': 'older_logged_median_ms', 'value': old_median},
    ])
    summary_path = RESULTS_DIR / f'latency_llm_summary_{run_tag}.csv'
    summary.to_csv(summary_path, index=False)
    print(f"Saved: {summary_path.resolve()}")


if __name__ == '__main__':
    main()
