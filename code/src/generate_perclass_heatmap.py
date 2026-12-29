"""
generate_perclass_heatmap.py
==============================
Task 2c (optional) for v6: per-class recall heatmap, D_Z subtypes x 3 models.
Uses the already-computed, already-verified results/dm_per_class_recall.csv
(no retraining, no new numbers).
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


def main():
    df = pd.read_csv(RESULTS_DIR / 'dm_per_class_recall.csv')
    df = df.sort_values('n_flows', ascending=False).reset_index(drop=True)
    figdata_dir = VIS_DIR / 'figure_data'
    figdata_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(figdata_dir / 'fig6_perclass_recall_heatmap.csv', index=False)

    cols = ['XGBoost_recall', 'IsolationForest_recall', 'LLM_recall (reused cached predictions)']
    labels = ['XGBoost', 'Isolation Forest', 'LLM agent']
    mat = df[cols].values
    row_labels = [f"{row.attack_type} (n={row.n_flows})" for row in df.itertuples()]

    sns.set_theme(style="white", context="paper", font_scale=1.0)
    fig, ax = plt.subplots(figsize=(6.5, 8.5))
    sns.heatmap(mat, annot=True, fmt='.2f', cmap='RdYlGn', vmin=0, vmax=1,
                xticklabels=labels, yticklabels=row_labels, cbar_kws={'label': 'Recall on $D_Z$'},
                linewidths=0.4, linecolor='white', ax=ax)
    ax.set_title('Per-Class Recall on $D_Z$ (17 Zero-Day Attack Subtypes, NSL-KDD)')
    fig.tight_layout()
    out_path = VIS_DIR / 'perclass_recall_heatmap.png'
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {out_path.resolve()}")


if __name__ == '__main__':
    main()
