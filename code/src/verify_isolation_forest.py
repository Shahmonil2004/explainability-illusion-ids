"""
verify_isolation_forest.py
===========================
Re-trains Isolation Forest at random_state in {42, 123, 456} -- everything
else held fixed (same official NSL-KDD train/test split, same normal-only
67,343-row training subset, same preprocessor, same D_M) -- and reports
AUROC per seed plus mean +/- std, to check whether the original AUROC=0.950
result is robust to the model's own internal randomness or was a lucky
single-seed draw.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

sys.path.insert(0, str(Path(__file__).parent))
from evaluate_dm import (build_dm, FEATURE_COLS, CKPT_DIR, RESULTS_DIR,
                          PREPROCESSOR_CKPT_PATH, FPR_TARGET)  # noqa: E402

SEEDS = [42, 123, 456]


def main():
    train_df, d_z, d_n, d_m = build_dm()

    ct = joblib.load(PREPROCESSOR_CKPT_PATH)
    print(f"Loaded existing preprocessor: {PREPROCESSOR_CKPT_PATH.resolve()}")

    normal_df = train_df[train_df['label'] == 'normal']
    X_normal = ct.transform(normal_df[FEATURE_COLS])
    X_m = ct.transform(d_m[FEATURE_COLS])
    y_true = d_m['y_true'].values
    print(f"Training rows (normal-only, KDDTrain+): {len(normal_df)}")
    print(f"Evaluation rows (D_M): {len(d_m)}\n")

    rows = []
    for seed in SEEDS:
        model = IsolationForest(n_estimators=100, contamination='auto',
                                 random_state=seed, n_jobs=-1)
        model.fit(X_normal)

        scores = -model.decision_function(X_m)  # higher = more anomalous
        pred = (model.predict(X_m) == -1).astype(int)

        auroc = roc_auc_score(y_true, scores)
        auprc = average_precision_score(y_true, scores)
        fpr_default = float((pred[y_true == 0] == 1).mean())
        fpr_curve, tpr_curve, _ = roc_curve(y_true, scores)
        idx = max(int(np.searchsorted(fpr_curve, FPR_TARGET, side='right')) - 1, 0)
        recall_at_fpr1 = float(tpr_curve[idx])

        rows.append({
            'seed': seed, 'AUROC': auroc, 'AUPRC': auprc,
            'FPR_default': fpr_default, 'Recall_at_FPR_1pct': recall_at_fpr1,
        })
        print(f"seed={seed:>4}  AUROC={auroc:.6f}  AUPRC={auprc:.6f}  "
              f"FPR_default={fpr_default:.6f}  Recall@FPR1%={recall_at_fpr1:.6f}")

    df = pd.DataFrame(rows)
    print("\n" + "=" * 70)
    print("ISOLATION FOREST — SEED ROBUSTNESS CHECK (n=3 seeds)")
    print("=" * 70)
    for col in ['AUROC', 'AUPRC', 'FPR_default', 'Recall_at_FPR_1pct']:
        print(f"{col:<22} mean={df[col].mean():.6f}  std={df[col].std(ddof=1):.6f}  "
              f"min={df[col].min():.6f}  max={df[col].max():.6f}")

    out_path = RESULTS_DIR / 'isolation_forest_seed_sweep.csv'
    df.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path.resolve()}")


if __name__ == '__main__':
    main()
