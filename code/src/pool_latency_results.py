"""
pool_latency_results.py
=========================
Pools all independent latency benchmark occasions (XGBoost: run1-run6;
LLM agent: run1-run2) into the final headline numbers for the v7
manuscript. Reports the pooled grand median (over every raw single-call
timing, across all runs) and the per-run range, per the agreed protocol:
use the median for the headline, state the range, don't overclaim
precision.
"""
from pathlib import Path
import pandas as pd
import numpy as np

RESULTS_DIR = Path(__file__).parent.parent / 'results'

XGB_RUNS = ['run1', 'run2', 'run3', 'run4', 'run5', 'run6']
LLM_RUNS = ['run1', 'run2']


def main():
    # ---------------------------------------------------- XGBoost single
    all_single = []
    per_run_medians = {}
    for tag in XGB_RUNS:
        df = pd.read_csv(RESULTS_DIR / f'latency_xgb_single_raw_{tag}.csv')
        per_run_medians[tag] = float(df['latency_ms'].median())
        all_single.append(df)
    pooled_single = pd.concat(all_single, ignore_index=True)
    pooled_single.to_csv(RESULTS_DIR / 'latency_xgb_single_pooled.csv', index=False)

    grand_median = float(pooled_single['latency_ms'].median())
    grand_mean = float(pooled_single['latency_ms'].mean())
    p5 = float(np.percentile(pooled_single['latency_ms'], 5))
    p95 = float(np.percentile(pooled_single['latency_ms'], 95))
    run_median_min = min(per_run_medians.values())
    run_median_max = max(per_run_medians.values())
    median_of_run_medians = float(np.median(list(per_run_medians.values())))

    print("XGBoost single-sample, per-run medians:")
    for tag, m in per_run_medians.items():
        print(f"  {tag}: {m:.6f} ms")
    print(f"\nPooled grand median (all {len(pooled_single)} calls across "
          f"{len(XGB_RUNS)} runs): {grand_median:.6f} ms")
    print(f"Pooled grand mean: {grand_mean:.6f} ms")
    print(f"Pooled p5-p95: {p5:.6f} - {p95:.6f} ms")
    print(f"Median of per-run medians: {median_of_run_medians:.6f} ms")
    print(f"Range of per-run medians: {run_median_min:.6f} - {run_median_max:.6f} ms")

    # ---------------------------------------------------- XGBoost batched
    all_batch = []
    for tag in XGB_RUNS:
        df = pd.read_csv(RESULTS_DIR / f'latency_xgb_batch_raw_{tag}.csv')
        all_batch.append(df)
    pooled_batch = pd.concat(all_batch, ignore_index=True)
    pooled_batch.to_csv(RESULTS_DIR / 'latency_xgb_batch_pooled.csv', index=False)
    batch_median = float(pooled_batch['ms_per_flow'].median())
    batch_min = float(pooled_batch['ms_per_flow'].min())
    batch_max = float(pooled_batch['ms_per_flow'].max())
    print(f"\nXGBoost batched pooled ({len(pooled_batch)} reps across "
          f"{len(XGB_RUNS)} runs): median={batch_median:.6f} ms/flow "
          f"(range {batch_min:.6f}-{batch_max:.6f})")

    # --------------------------------------------------------- LLM agent
    all_llm = []
    llm_run_medians = {}
    for tag in LLM_RUNS:
        df = pd.read_csv(RESULTS_DIR / f'latency_llm_raw_{tag}.csv')
        timed = df[df['phase'] == 'timed']
        llm_run_medians[tag] = float(timed['latency_ms'].median())
        all_llm.append(timed)
    pooled_llm = pd.concat(all_llm, ignore_index=True)
    pooled_llm.to_csv(RESULTS_DIR / 'latency_llm_pooled.csv', index=False)
    llm_grand_median = float(pooled_llm['latency_ms'].median())
    llm_grand_mean = float(pooled_llm['latency_ms'].mean())
    llm_p5 = float(np.percentile(pooled_llm['latency_ms'], 5))
    llm_p95 = float(np.percentile(pooled_llm['latency_ms'], 95))
    print(f"\nLLM agent (single-thread) per-run medians: {llm_run_medians}")
    print(f"Pooled grand median ({len(pooled_llm)} calls): {llm_grand_median:.6f} ms")
    print(f"Pooled grand mean: {llm_grand_mean:.6f} ms")
    print(f"Pooled p5-p95: {llm_p5:.4f} - {llm_p95:.4f} ms")

    # ---------------------------------------------------------- ratios
    ratio_median = llm_grand_median / grand_median
    ratio_low = min(llm_run_medians.values()) / run_median_max
    ratio_high = max(llm_run_medians.values()) / run_median_min
    print(f"\nHeadline ratio (pooled grand medians): {ratio_median:.1f}x")
    print(f"Plausible range (best-case / worst-case across individual run medians): "
          f"{ratio_low:.1f}x - {ratio_high:.1f}x")
    print(f"XGBoost batched vs single ratio: {grand_median/batch_median:.1f}x")

    summary = pd.DataFrame([
        {'metric': 'xgb_single_grand_median_ms', 'value': grand_median},
        {'metric': 'xgb_single_grand_mean_ms', 'value': grand_mean},
        {'metric': 'xgb_single_p5_ms', 'value': p5},
        {'metric': 'xgb_single_p95_ms', 'value': p95},
        {'metric': 'xgb_single_run_median_min_ms', 'value': run_median_min},
        {'metric': 'xgb_single_run_median_max_ms', 'value': run_median_max},
        {'metric': 'xgb_batched_median_ms', 'value': batch_median},
        {'metric': 'xgb_batched_min_ms', 'value': batch_min},
        {'metric': 'xgb_batched_max_ms', 'value': batch_max},
        {'metric': 'llm_single_grand_median_ms', 'value': llm_grand_median},
        {'metric': 'llm_single_grand_mean_ms', 'value': llm_grand_mean},
        {'metric': 'llm_single_p5_ms', 'value': llm_p5},
        {'metric': 'llm_single_p95_ms', 'value': llm_p95},
        {'metric': 'ratio_median_headline', 'value': ratio_median},
        {'metric': 'ratio_plausible_low', 'value': ratio_low},
        {'metric': 'ratio_plausible_high', 'value': ratio_high},
        {'metric': 'ratio_xgb_single_vs_batched', 'value': grand_median / batch_median},
    ])
    summary.to_csv(RESULTS_DIR / 'latency_final_summary.csv', index=False)
    print(f"\nSaved: {(RESULTS_DIR / 'latency_final_summary.csv').resolve()}")


if __name__ == '__main__':
    main()
