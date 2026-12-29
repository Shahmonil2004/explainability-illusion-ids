"""Figure 3 for llm_ids_springer_v11.tex (copy-and-replace of generate_dm_plots.py).

Reads only results/dm_rowlevel_scores.csv and results/v11_*.csv. No inference.
Writes visuals/dm_metrics_barchart_v11.png and its plotted-data snapshot.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / 'results'
VIS = ROOT / 'visuals'
SEEDS = (42, 123, 456)


def load():
    rows = pd.read_csv(RESULTS / 'dm_rowlevel_scores.csv')
    ci = pd.read_csv(RESULTS / 'v11_bootstrap_ci.csv')
    ci = ci[ci['dataset'] == 'D_M'].set_index('model')
    op = pd.read_csv(RESULTS / 'v11_operating_points.csv').set_index('model')
    y = rows['y_true']
    seed_auroc = [roc_auc_score(y, rows[f'if_score_seed{s}']) for s in SEEDS]
    data = pd.DataFrame({
        'model': ['XGBoost', 'Isolation Forest 3-seed mean', 'DistilBERT agent'],
        'AUROC': [roc_auc_score(y, rows['xgb_score']), np.mean(seed_auroc),
                  roc_auc_score(y, rows['distilbert_score'])],
        'AUROC_seed_std': [np.nan, np.std(seed_auroc, ddof=1), np.nan],
    })
    data['CI95_low'] = ci.loc[data['model'], 'CI95_low'].to_numpy()
    data['CI95_high'] = ci.loc[data['model'], 'CI95_high'].to_numpy()
    assert np.allclose(data['AUROC'], ci.loc[data['model'], 'AUROC'], atol=1e-6)
    # DistilBERT has no operating-point row; take its oracle recall from the dedup table's full column.
    dedup = pd.read_csv(RESULTS / 'v11_dedup_table.csv').set_index('model')
    data['recall_oracle'] = dedup.loc[
        ['XGBoost', 'Isolation Forest (3-seed mean)', 'DistilBERT agent'],
        'full_Recall_at_FPR_1pct'].to_numpy()
    data['recall_seed_std'] = [np.nan,
                               op.loc['Isolation Forest 3-seed std', 'oracle_recall_at_FPR_1pct'],
                               np.nan]
    return data


def main():
    data = load()
    data.to_csv(VIS / 'figure_data' / 'fig3_dm_metrics_barchart_v11.csv', index=False)
    print(data.to_string(index=False))

    plt.rcParams.update({'font.size': 12, 'axes.titlesize': 13, 'axes.labelsize': 13,
                         'xtick.labelsize': 12, 'ytick.labelsize': 12})
    labels = ['XGBoost', 'Isolation\nForest', 'DistilBERT\nagent']
    colors = ['#4878d0', '#ee854a', '#6acc64']
    x = np.arange(3)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 5.6))
    for ax in (a, b):
        ax.bar(x, [0, 0, 0])
        ax.set_xticks(x, labels)
        ax.set_ylim(0, 1.18)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.spines[['top', 'right']].set_visible(False)

    a.bar(x, data['AUROC'], color=colors, edgecolor='black', linewidth=0.6)
    b.bar(x, data['recall_oracle'], color=colors, edgecolor='black', linewidth=0.6)

    # 95% bootstrap CI (black); seed std for Isolation Forest (red, offset).
    err = [data['AUROC'] - data['CI95_low'], data['CI95_high'] - data['AUROC']]
    a.errorbar(x - 0.12, data['AUROC'], yerr=err, fmt='none', ecolor='black', capsize=4, lw=1.4)
    a.errorbar(1.12, data['AUROC'][1], yerr=data['AUROC_seed_std'][1], fmt='none',
               ecolor='#b40000', capsize=4, lw=1.4)
    b.errorbar(1, data['recall_oracle'][1], yerr=data['recall_seed_std'][1], fmt='none',
               ecolor='#b40000', capsize=4, lw=1.4)
    chance = a.axhline(0.5, color='gray', ls='--', lw=1)

    for i, r in data.iterrows():
        a.text(i, r['AUROC'] + 0.035, f"{r['AUROC']:.3f}", ha='center')
        top = r['recall_oracle'] + (0 if np.isnan(r['recall_seed_std']) else r['recall_seed_std'])
        value = f"{r['recall_oracle']:.4f}" if r['recall_oracle'] < 0.001 else f"{r['recall_oracle']:.3f}"
        b.text(i, top + 0.025, value, ha='center')

    a.set_title('AUROC')
    a.set_ylabel('AUROC on $D_M$')
    b.set_title('Recall\noracle threshold, 1% FPR')
    b.set_ylabel('Recall on $D_M$')

    handles = [
        Line2D([], [], color='black', marker='_', ls='-', lw=1.4, label='95% bootstrap CI (AUROC)'),
        Line2D([], [], color='#b40000', lw=1.4, label='Std over seeds 42/123/456 (Isolation Forest mean)'),
        chance,
    ]
    chance.set_label('Random-chance AUROC (0.5)')
    fig.legend(handles=handles, loc='lower center', ncol=1, frameon=False, fontsize=12)
    fig.tight_layout(rect=(0, 0.17, 1, 1), w_pad=1.0)
    fig.savefig(VIS / 'dm_metrics_barchart_v11.png', dpi=300)


if __name__ == '__main__':
    main()
