"""
generate_roc_curves.py
=======================
Task 2b for v6: dm_roc_curves.png.

Isolation Forest's Table 1 AUROC (0.9427 +/- 0.0089) is a MEAN across seeds
{42, 123, 456} (see results/isolation_forest_seed_sweep.csv), so no single
IF model's ROC curve can equal it exactly. This script retrains IF at
seeds 123 and 456 (seed 42 reuses the existing checkpoint), verifies each
seed's AUROC against the already-recorded isolation_forest_seed_sweep.csv
values, then averages the 3 seeds' ROC curves (TPR interpolated onto a
common FPR grid) with a +/-1 std shaded band.

XGBoost and the LLM agent are deterministic / n=1 respectively, so their
single checkpointed-model ROC curves are plotted directly and already
match Table 1 exactly (checked below too).

STOPS (raises, does not silently continue) if any seed's recomputed AUROC
disagrees with the previously-recorded isolation_forest_seed_sweep.csv
value by more than 1e-4, or if the XGBoost/LLM AUROC disagrees with
Table 1 by more than 1e-4.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, roc_curve
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).parent))
from evaluate_dm import (build_dm, FEATURE_COLS, CKPT_DIR, RESULTS_DIR,
                          PREPROCESSOR_CKPT_PATH, XGB_CKPT_PATH,
                          IFOREST_CKPT_PATH, get_llm_predictions_for_dm)  # noqa: E402

VIS_DIR = Path(__file__).parent.parent / 'visuals'
FIGDATA_DIR = VIS_DIR / 'figure_data'
TOL = 1e-4

SEEDS = [42, 123, 456]
TABLE1_AUROC = {'XGBoost': 0.9395, 'IsolationForest': 0.9427, 'LLM_agent': 0.1212}


def stop(msg):
    raise RuntimeError(f"STOP — verification failed: {msg}")


def main():
    train_df, d_z, d_n, d_m = build_dm()
    ct = joblib.load(PREPROCESSOR_CKPT_PATH)
    X_m = ct.transform(d_m[FEATURE_COLS])
    y_true = d_m['y_true'].values

    prev_sweep = pd.read_csv(RESULTS_DIR / 'isolation_forest_seed_sweep.csv').set_index('seed')

    # ---------------------------------------------------------------- XGBoost
    xgb_model = XGBClassifier()
    xgb_model.load_model(str(XGB_CKPT_PATH))
    xgb_scores = xgb_model.predict_proba(X_m)[:, 1]
    xgb_auroc = roc_auc_score(y_true, xgb_scores)
    print(f"[XGBoost] recomputed AUROC={xgb_auroc:.6f} (Table 1: {TABLE1_AUROC['XGBoost']})")
    if abs(xgb_auroc - TABLE1_AUROC['XGBoost']) > TOL:
        stop(f"XGBoost AUROC {xgb_auroc:.6f} != Table 1's {TABLE1_AUROC['XGBoost']}")
    xgb_fpr, xgb_tpr, _ = roc_curve(y_true, xgb_scores)

    # ------------------------------------------------------------- LLM agent
    llm_pred, llm_scores, zd_cache, dn_cache = get_llm_predictions_for_dm(d_z, d_n)
    llm_auroc = roc_auc_score(y_true, llm_scores)
    print(f"[LLM_agent] recomputed AUROC={llm_auroc:.6f} (Table 1: {TABLE1_AUROC['LLM_agent']})")
    if abs(llm_auroc - TABLE1_AUROC['LLM_agent']) > TOL:
        stop(f"LLM_agent AUROC {llm_auroc:.6f} != Table 1's {TABLE1_AUROC['LLM_agent']}")
    llm_fpr, llm_tpr, _ = roc_curve(y_true, llm_scores)

    # --------------------------------------------------------- Isolation Forest
    normal_df = train_df[train_df['label'] == 'normal']
    X_normal = ct.transform(normal_df[FEATURE_COLS])

    seed_aurocs = {}
    seed_curves = {}
    for seed in SEEDS:
        if seed == 42:
            model = joblib.load(IFOREST_CKPT_PATH)
            print(f"[IsolationForest seed=42] loaded existing checkpoint: {IFOREST_CKPT_PATH.name}")
        else:
            model = IsolationForest(n_estimators=100, contamination='auto',
                                     random_state=seed, n_jobs=-1)
            model.fit(X_normal)
            ckpt_path = CKPT_DIR / f'isolation_forest_seed{seed}.joblib'
            joblib.dump(model, ckpt_path)
            print(f"[IsolationForest seed={seed}] retrained, saved: {ckpt_path.name}")

        scores = -model.decision_function(X_m)
        auroc = roc_auc_score(y_true, scores)
        prev = prev_sweep.loc[seed, 'AUROC']
        print(f"  AUROC={auroc:.6f}  (previously recorded for this seed: {prev:.6f})")
        if abs(auroc - prev) > TOL:
            stop(f"IsolationForest seed={seed} AUROC {auroc:.6f} != "
                 f"previously recorded {prev:.6f} (isolation_forest_seed_sweep.csv)")
        seed_aurocs[seed] = auroc
        fpr, tpr, _ = roc_curve(y_true, scores)
        seed_curves[seed] = (fpr, tpr)

    mean_auroc = float(np.mean(list(seed_aurocs.values())))
    std_auroc = float(np.std(list(seed_aurocs.values()), ddof=1))
    print(f"\n[IsolationForest] mean AUROC across 3 seeds = {mean_auroc:.6f} +/- {std_auroc:.6f}")
    if abs(mean_auroc - TABLE1_AUROC['IsolationForest']) > TOL:
        stop(f"IsolationForest mean AUROC {mean_auroc:.6f} != Table 1's "
             f"{TABLE1_AUROC['IsolationForest']}")
    if abs(std_auroc - 0.0089) > 5e-4:
        stop(f"IsolationForest AUROC std {std_auroc:.6f} != Table 1's reported 0.0089")
    print("All verification checks passed.\n")

    # Interpolate each seed's TPR onto a common FPR grid, then average.
    fpr_grid = np.linspace(0, 1, 1000)
    tpr_interp = np.zeros((len(SEEDS), len(fpr_grid)))
    for i, seed in enumerate(SEEDS):
        fpr, tpr = seed_curves[seed]
        tpr_interp[i] = np.interp(fpr_grid, fpr, tpr)
    tpr_mean = tpr_interp.mean(axis=0)
    tpr_std = tpr_interp.std(axis=0, ddof=1)

    # ------------------------------------------------------------------ plot
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    colors = sns.color_palette("muted")[:3]

    fig, ax = plt.subplots(figsize=(7, 6.5))

    ax.plot(xgb_fpr, xgb_tpr, color=colors[0], linewidth=1.8,
            label=f"XGBoost (AUROC={TABLE1_AUROC['XGBoost']:.4f})")
    ax.plot(fpr_grid, tpr_mean, color=colors[1], linewidth=1.8,
            label=f"Isolation Forest (AUROC={TABLE1_AUROC['IsolationForest']:.4f}$\\pm$0.0089)")
    ax.fill_between(fpr_grid, np.clip(tpr_mean - tpr_std, 0, 1),
                     np.clip(tpr_mean + tpr_std, 0, 1), color=colors[1], alpha=0.25,
                     label='Isolation Forest $\\pm$1 std (3 seeds)')
    ax.plot(llm_fpr, llm_tpr, color=colors[2], linewidth=1.8,
            label=f"LLM agent (AUROC={TABLE1_AUROC['LLM_agent']:.4f})")

    ax.plot([0, 1], [0, 1], linestyle='--', color='gray', linewidth=1, label='Chance')
    ax.axvline(0.01, color='black', linestyle=':', linewidth=1, label='FPR = 1%')

    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curves on $D_M$')
    ax.legend(loc='lower right', fontsize=8.5)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)

    fig.tight_layout()
    out_path = VIS_DIR / 'dm_roc_curves.png'
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {out_path.resolve()}")

    FIGDATA_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        'fpr_grid': fpr_grid, 'xgb_tpr': np.interp(fpr_grid, xgb_fpr, xgb_tpr),
        'if_tpr_mean': tpr_mean, 'if_tpr_std': tpr_std,
        'llm_tpr': np.interp(fpr_grid, llm_fpr, llm_tpr),
    }).to_csv(FIGDATA_DIR / 'fig4_roc_curves.csv', index=False)
    print(f"Saved figure data: {(FIGDATA_DIR / 'fig4_roc_curves.csv').resolve()}")


if __name__ == '__main__':
    main()
