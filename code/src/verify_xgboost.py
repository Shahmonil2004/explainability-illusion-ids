"""
verify_xgboost.py
==================
Same seed-robustness check as verify_isolation_forest.py, for XGBoost.
Note: the current XGBClassifier config (n_estimators=200, max_depth=6,
eval_metric='logloss') does not set subsample/colsample_bytree, which
default to 1.0 (no row/column subsampling) -- the only randomness source
random_state controls. So this sweep also serves to confirm (not assume)
whether XGBoost's result is actually seed-sensitive at all with this config.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).parent))
from evaluate_dm import (build_dm, FEATURE_COLS, RESULTS_DIR,
                          PREPROCESSOR_CKPT_PATH, FPR_TARGET)  # noqa: E402

SEEDS = [42, 123, 456]


def main():
    train_df, d_z, d_n, d_m = build_dm()

    ct = joblib.load(PREPROCESSOR_CKPT_PATH)
    print(f"Loaded existing preprocessor: {PREPROCESSOR_CKPT_PATH.resolve()}")

    y_train = (train_df['label'] != 'normal').astype(int).values
    X_train = ct.transform(train_df[FEATURE_COLS])
    X_m = ct.transform(d_m[FEATURE_COLS])
    y_true = d_m['y_true'].values
    print(f"Training rows (KDDTrain+, full): {len(train_df)}")
    print(f"Evaluation rows (D_M): {len(d_m)}\n")

    rows = []
    for seed in SEEDS:
        model = XGBClassifier(n_estimators=200, max_depth=6, eval_metric='logloss',
                               n_jobs=-1, random_state=seed)
        model.fit(X_train, y_train)

        scores = model.predict_proba(X_m)[:, 1]
        pred = (scores >= 0.5).astype(int)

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
    print("XGBOOST — SEED ROBUSTNESS CHECK (n=3 seeds)")
    print("=" * 70)
    for col in ['AUROC', 'AUPRC', 'FPR_default', 'Recall_at_FPR_1pct']:
        print(f"{col:<22} mean={df[col].mean():.6f}  std={df[col].std(ddof=1):.6f}  "
              f"min={df[col].min():.6f}  max={df[col].max():.6f}")

    out_path = RESULTS_DIR / 'xgboost_seed_sweep.csv'
    df.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path.resolve()}")


if __name__ == '__main__':
    main()
