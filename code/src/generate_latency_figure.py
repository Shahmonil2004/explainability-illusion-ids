"""
generate_latency_figure.py
=============================
Regenerates Figure 5 (dm_latency_vs_accuracy.png) for v7, reading real,
file-backed latency numbers from results/latency_final_summary.csv (the
pooled output of 6 independent XGBoost benchmark occasions and 2
independent LLM-agent occasions -- see src/benchmark_xgb_latency.py,
src/benchmark_llm_latency.py, src/pool_latency_results.py, and
logs/latency_environment.txt for the full protocol). Replaces the old
version of this script, which had the latency numbers hardcoded as a
Python dict with no saved source file behind them.

Both models' single-sample latency were measured under the SAME
single-thread-CPU configuration (XGBoost nthread=1, torch
set_num_threads(1)) for a fair, hardware-comparable ratio; this is stated
on the figure itself, not just in the caption.
"""
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

REPO_ROOT = Path(__file__).parent.parent
RESULTS_DIR = REPO_ROOT / 'results'
VIS_DIR = REPO_ROOT / 'visuals'
FIGDATA_DIR = VIS_DIR / 'figure_data'


def main():
    metrics = pd.read_csv(RESULTS_DIR / 'dm_metrics.csv').set_index('model')
    lat = pd.read_csv(RESULTS_DIR / 'latency_final_summary.csv').set_index('metric')['value']

    xgb_median = lat['xgb_single_grand_median_ms']
    xgb_lo = lat['xgb_single_run_median_min_ms']
    xgb_hi = lat['xgb_single_run_median_max_ms']
    llm_median = lat['llm_single_grand_median_ms']
    llm_lo = min(pd.read_csv(RESULTS_DIR / 'latency_llm_raw_run1.csv').query("phase=='timed'")['latency_ms'].median(),
                 pd.read_csv(RESULTS_DIR / 'latency_llm_raw_run2.csv').query("phase=='timed'")['latency_ms'].median())
    llm_hi = max(pd.read_csv(RESULTS_DIR / 'latency_llm_raw_run1.csv').query("phase=='timed'")['latency_ms'].median(),
                 pd.read_csv(RESULTS_DIR / 'latency_llm_raw_run2.csv').query("phase=='timed'")['latency_ms'].median())

    points = {
        'XGBoost': {'median': xgb_median, 'lo': xgb_lo, 'hi': xgb_hi,
                    'auroc': metrics.loc['XGBoost', 'AUROC']},
        'LLM_agent': {'median': llm_median, 'lo': llm_lo, 'hi': llm_hi,
                      'auroc': metrics.loc['LLM_agent', 'AUROC']},
    }

    # Save the exact plotted data table for provenance.
    FIGDATA_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(points).T.to_csv(FIGDATA_DIR / 'fig5_latency_vs_accuracy.csv')

    # Print width for this figure: 0.8 * textwidth = 0.8 * 438.17227pt
    # = 4.850in. figsize chosen (together with the explicit fontsizes
    # below) so the smallest text prints at >=8pt; verified empirically
    # by rendering and inspecting, not just computed.
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.5)
    colors = sns.color_palette("muted")

    fig, ax = plt.subplots(figsize=(4.3, 3.6))
    for i, (model, d) in enumerate(points.items()):
        ax.errorbar(d['median'], d['auroc'],
                    xerr=[[d['median'] - d['lo']], [d['hi'] - d['median']]],
                    fmt='o', markersize=9, color=colors[i], ecolor=colors[i],
                    elinewidth=1.5, capsize=4, zorder=3, label=model)
        ax.annotate(f"{model}\n{d['median']:.3g} ms/flow\n"
                    f"range {d['lo']:.3g}-{d['hi']:.3g} ms",
                    (d['median'], d['auroc']),
                    textcoords="offset points", xytext=(8, -14), fontsize=11)

    ax.set_xscale('log')
    ax.axhline(0.5, color='gray', linestyle='--', linewidth=1, label='Random chance (0.5)')
    ax.set_xlabel('Latency (ms/flow, single-sample,\nsingle-thread CPU, log scale)', fontsize=12)
    ax.set_ylabel('AUROC on $D_M$', fontsize=12)
    ax.set_ylim(0, 1.15)
    ax.set_xlim(0.08, 3000)
    ax.set_title('Latency vs. Accuracy on $D_M$\n(single-thread CPU, both models)', fontsize=12.5)
    ax.tick_params(axis='both', labelsize=11)
    ax.legend(loc='lower left', fontsize=10.5, framealpha=0.9)
    ax.grid(True, which='both', linestyle='--', alpha=0.5)

    fig.tight_layout()
    out_path = VIS_DIR / 'dm_latency_vs_accuracy.png'
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {out_path.resolve()}")
    print(f"Saved data table: {(FIGDATA_DIR / 'fig5_latency_vs_accuracy.csv').resolve()}")
    print(points)


if __name__ == '__main__':
    main()
