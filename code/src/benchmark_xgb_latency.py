"""
benchmark_xgb_latency.py
==========================
XGBoost single-sample and batched latency, per the exact protocol specified
for v7's latency re-benchmark: nthread=1, 200-call warmup, then 5,000
single-sample predict_proba calls (5 batches of 1,000), plus 10 repeats of
one batched predict_proba call over the full D_M (13,461 rows). Every raw
timing is saved so the headline numbers in the paper are reproducible from
a file, not a script-internal constant.

Run with: python src/benchmark_xgb_latency.py <run_tag>
<run_tag> distinguishes run1 / run2 (the two independent occasions required
by the protocol) in the output filenames.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).parent))
from evaluate_dm import build_dm, FEATURE_COLS, PREPROCESSOR_CKPT_PATH, XGB_CKPT_PATH

REPO_ROOT = Path(__file__).parent.parent
RESULTS_DIR = REPO_ROOT / 'results'

N_WARMUP = 200
N_SINGLE_TOTAL = 5000
N_SINGLE_BATCHES = 5
N_PER_BATCH = N_SINGLE_TOTAL // N_SINGLE_BATCHES
N_REPS_BATCHED = 10
MASTER_SEED = 42


def main():
    run_tag = sys.argv[1] if len(sys.argv) > 1 else 'run1'
    print(f"=== XGBoost latency benchmark: {run_tag} ===")

    train_df, d_z, d_n, d_m = build_dm()
    ct = joblib.load(PREPROCESSOR_CKPT_PATH)
    X_m = ct.transform(d_m[FEATURE_COLS])
    n_rows = X_m.shape[0]

    model = XGBClassifier()
    model.load_model(str(XGB_CKPT_PATH))
    model.set_params(nthread=1)
    print(f"XGBoost nthread forced to 1 for this benchmark (model.get_params()['nthread']="
          f"{model.get_params().get('nthread')})")

    rng = np.random.default_rng(MASTER_SEED if run_tag == 'run1' else MASTER_SEED + 1000)

    # ---------------------------------------------------------- warmup
    idx_warmup = rng.integers(0, n_rows, size=N_WARMUP)
    for i in idx_warmup:
        model.predict_proba(X_m[i:i + 1])
    print(f"Warmup: {N_WARMUP} calls done (discarded).")

    # ------------------------------------------------- single-sample, 5x1000
    all_rows = []
    for batch in range(N_SINGLE_BATCHES):
        idx_batch = rng.integers(0, n_rows, size=N_PER_BATCH)
        for j, i in enumerate(idx_batch):
            row = X_m[i:i + 1]
            t0 = time.perf_counter()
            model.predict_proba(row)
            ms = (time.perf_counter() - t0) * 1000
            all_rows.append({'run_tag': run_tag, 'batch': batch, 'call_in_batch': j,
                              'row_index': int(i), 'latency_ms': ms})
        batch_vals = [r['latency_ms'] for r in all_rows if r['batch'] == batch]
        print(f"  batch {batch}: n={len(batch_vals)}  mean={np.mean(batch_vals):.6f}  "
              f"median={np.median(batch_vals):.6f}")

    df_single = pd.DataFrame(all_rows)
    single_path = RESULTS_DIR / f'latency_xgb_single_raw_{run_tag}.csv'
    df_single.to_csv(single_path, index=False)
    print(f"Saved: {single_path.resolve()}  (n={len(df_single)})")

    times = df_single['latency_ms'].values
    overall_mean = float(times.mean())
    overall_median = float(np.median(times))
    p5, p95 = float(np.percentile(times, 5)), float(np.percentile(times, 95))
    batch_medians = df_single.groupby('batch')['latency_ms'].median().values
    median_of_batch_medians = float(np.median(batch_medians))

    print(f"\nXGBoost single-sample summary ({run_tag}):")
    print(f"  overall mean   = {overall_mean:.6f} ms")
    print(f"  overall median = {overall_median:.6f} ms")
    print(f"  p5-p95         = {p5:.6f} - {p95:.6f} ms")
    print(f"  median-of-batch-medians = {median_of_batch_medians:.6f} ms")

    # ------------------------------------------------------------ batched
    batch_rows = []
    for rep in range(N_REPS_BATCHED):
        t0 = time.perf_counter()
        model.predict_proba(X_m)
        total_s = time.perf_counter() - t0
        ms_per_flow = (total_s * 1000) / n_rows
        batch_rows.append({'run_tag': run_tag, 'rep': rep, 'total_s': total_s,
                            'n_rows': n_rows, 'ms_per_flow': ms_per_flow})
    df_batch = pd.DataFrame(batch_rows)
    batch_path = RESULTS_DIR / f'latency_xgb_batch_raw_{run_tag}.csv'
    df_batch.to_csv(batch_path, index=False)
    print(f"Saved: {batch_path.resolve()}  (n={len(df_batch)})")

    batch_median = float(df_batch['ms_per_flow'].median())
    print(f"\nXGBoost batched summary ({run_tag}): median={batch_median:.6f} ms/flow "
          f"(range {df_batch['ms_per_flow'].min():.6f}-{df_batch['ms_per_flow'].max():.6f})")

    summary = pd.DataFrame([
        {'run_tag': run_tag, 'metric': 'single_mean_ms', 'value': overall_mean},
        {'run_tag': run_tag, 'metric': 'single_median_ms', 'value': overall_median},
        {'run_tag': run_tag, 'metric': 'single_p5_ms', 'value': p5},
        {'run_tag': run_tag, 'metric': 'single_p95_ms', 'value': p95},
        {'run_tag': run_tag, 'metric': 'single_median_of_batch_medians_ms', 'value': median_of_batch_medians},
        {'run_tag': run_tag, 'metric': 'batched_median_ms', 'value': batch_median},
        {'run_tag': run_tag, 'metric': 'batched_min_ms', 'value': float(df_batch['ms_per_flow'].min())},
        {'run_tag': run_tag, 'metric': 'batched_max_ms', 'value': float(df_batch['ms_per_flow'].max())},
    ])
    summary_path = RESULTS_DIR / f'latency_xgb_summary_{run_tag}.csv'
    summary.to_csv(summary_path, index=False)
    print(f"Saved: {summary_path.resolve()}")


if __name__ == '__main__':
    main()
