"""
generate_dz_vs_dm_diagram.py
=============================
Task 2a for v6: dz_vs_dm_diagram.png.

Side-by-side: LEFT shows the D_Z-only evaluation (3,750 zero-day attacks,
0 normals) where precision=1.0 is a trivial artifact (no negatives exist
to misclassify). RIGHT shows D_M = D_Z + D_N (3,750 attacks + 9,711 real
normal flows) with the LLM agent's real FPR, TPR, and precision, computed
here directly from the agent's own cached per-flow decisions in
logs/agent_raw_predictions.jsonl (D_Z) and logs/agent_normal_predictions.jsonl
(D_N) -- not estimated or copied from a table.
"""
import json
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

REPO_ROOT = Path(__file__).parent.parent
LOGS_DIR = REPO_ROOT / 'logs'
VIS_DIR = REPO_ROOT / 'visuals'

ZD_PRED_CACHE = LOGS_DIR / 'agent_raw_predictions.jsonl'
DN_PRED_CACHE = LOGS_DIR / 'agent_normal_predictions.jsonl'


def load_jsonl(path):
    recs = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs


def main():
    zd_recs = load_jsonl(ZD_PRED_CACHE)
    dn_recs = load_jsonl(DN_PRED_CACHE)

    n_attacks = len(zd_recs)
    n_normals = len(dn_recs)

    # TP: D_Z flows the agent itself calls "attack". FP: D_N flows it calls "attack".
    tp = sum(1 for r in zd_recs if r['predicted_attack'])
    fn = n_attacks - tp
    fp = sum(1 for r in dn_recs if r['predicted_attack'])
    tn = n_normals - fp

    tpr = tp / n_attacks
    fpr = fp / n_normals
    precision_dm = tp / (tp + fp) if (tp + fp) > 0 else float('nan')
    precision_dz_only = 1.0  # trivial: no negatives present, so FP is undefined/zero by construction

    print(f"D_Z-only: n_attacks={n_attacks}, n_normals=0, precision={precision_dz_only:.3f} (trivial)")
    print(f"D_M:      n_attacks={n_attacks}, n_normals={n_normals}")
    print(f"          TP={tp}  FN={fn}  FP={fp}  TN={tn}")
    print(f"          TPR={tpr:.6f}  FPR={fpr:.6f}  precision={precision_dm:.6f}")

    # ---------------------------------------------------- figure data (provenance)
    FIGDATA_DIR = VIS_DIR / 'figure_data'
    FIGDATA_DIR.mkdir(parents=True, exist_ok=True)
    fig_data = pd.DataFrame([
        {'panel': 'D_Z-only', 'predicted_attack': True, 'actual_attack': True, 'count': tp, 'label': 'TP'},
        {'panel': 'D_Z-only', 'predicted_attack': False, 'actual_attack': True, 'count': fn, 'label': 'FN'},
        {'panel': 'D_M', 'predicted_attack': True, 'actual_attack': True, 'count': tp, 'label': 'TP'},
        {'panel': 'D_M', 'predicted_attack': False, 'actual_attack': True, 'count': fn, 'label': 'FN'},
        {'panel': 'D_M', 'predicted_attack': True, 'actual_attack': False, 'count': fp, 'label': 'FP'},
        {'panel': 'D_M', 'predicted_attack': False, 'actual_attack': False, 'count': tn, 'label': 'TN'},
    ])
    fig_data.to_csv(FIGDATA_DIR / 'fig2_dz_vs_dm_confusion.csv', index=False)

    # ------------------------------------------------------------------ plot
    # Print width for this figure: \textwidth = 438.17227pt = 6.062in
    # (confirmed via \showthe\textwidth under this manuscript's exact
    # geometry). figsize chosen, together with the explicit fontsizes
    # below, so the smallest text on this figure prints at >=8pt; verified
    # empirically by rendering and inspecting, not just computed.
    sns.set_theme(style="whitegrid", context="paper")
    colors = sns.color_palette("muted")
    tp_color, fn_color, fp_color, tn_color = colors[2], colors[3], colors[1], colors[0]

    TITLE_FS, LABEL_FS, TICK_FS, ANNOT_FS, SUPTITLE_FS = 16, 15, 15, 15, 19

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6))

    # LEFT: D_Z-only -- only TP/FN exist; FP/TN are structurally undefined
    # (zero negatives in D_Z), which is exactly why precision=1.0 is trivial.
    ax = axes[0]
    ax.bar(['Attacks\n(predicted\nattack: TP)', 'Attacks\n(predicted\nnormal: FN)',
            'Normals\n(no negatives\nexist in $D_Z$)'],
           [tp, fn, 0],
           color=[tp_color, fn_color, 'none'], edgecolor=['black', 'black', 'gray'],
           linewidth=0.6, hatch=[None, None, '//'])
    ax.set_ylabel('Number of flows', fontsize=LABEL_FS)
    ax.set_title(f'$D_Z$-only (flawed): precision=1.000 (trivial)',
                 fontsize=TITLE_FS)
    ax.tick_params(axis='both', labelsize=TICK_FS)
    # y-axis headroom based on the TALLEST bar in THIS panel (FN=2,748
    # is taller than TP=1,002 here -- using tp alone clipped the FN bar).
    left_max = max(tp, fn)
    for i, v in enumerate([tp, fn, 0]):
        ax.text(i, v + left_max * 0.03, f"{v}", ha='center', fontsize=ANNOT_FS)
    ax.set_ylim(0, left_max * 1.2)

    # RIGHT: D_M -- full 2x2 confusion breakdown (both classes present)
    ax = axes[1]
    labels = ['Attacks\n(TP)', 'Attacks\n(FN)', 'Normals\n(FP)', 'Normals\n(TN)']
    vals = [tp, fn, fp, tn]
    bar_colors = [tp_color, fn_color, fp_color, tn_color]
    ax.bar(labels, vals, color=bar_colors, edgecolor='black', linewidth=0.6)
    ax.set_ylabel('Number of flows', fontsize=LABEL_FS)
    ax.set_title(
        f'$D_M$ (corrected): precision={precision_dm:.3f}',
        fontsize=TITLE_FS
    )
    ax.tick_params(axis='both', labelsize=TICK_FS)
    right_max = max(vals)
    for i, v in enumerate(vals):
        ax.text(i, v + right_max * 0.025, f"{v}", ha='center', fontsize=ANNOT_FS)
    ax.set_ylim(0, right_max * 1.2)

    fig.suptitle('The $D_Z \\to D_M$ Evaluation Fix (LLM agent, NSL-KDD)',
                 fontsize=SUPTITLE_FS, y=0.998)
    fig.subplots_adjust(wspace=0.32)
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    out_path = VIS_DIR / 'dz_vs_dm_diagram.png'
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"\nSaved: {out_path.resolve()}")
    print(f"Saved figure data: {(FIGDATA_DIR / 'fig2_dz_vs_dm_confusion.csv').resolve()}")

    return {
        'n_attacks': n_attacks, 'n_normals': n_normals,
        'tp': tp, 'fn': fn, 'fp': fp, 'tn': tn,
        'tpr': tpr, 'fpr': fpr, 'precision_dm': precision_dm,
    }


if __name__ == '__main__':
    main()
