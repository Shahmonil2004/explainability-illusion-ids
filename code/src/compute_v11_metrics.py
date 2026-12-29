"""Phase-1 numbers for llm_ids_springer_v11.tex.

Cached predictions and saved XGBoost / Isolation Forest checkpoints only.
No training, no LLM inference. Writes results/v11_*.csv.
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from score_baselines_dm import (
    FEATURE_COLUMNS, LOGS_DIR, RESULTS_DIR, DATA_DIR, CHECKPOINT_DIR,
    _read_local, _load_dm, _load_baseline_scores,
)
import joblib
from xgboost import XGBClassifier

SEEDS = (42, 123, 456)
N_BOOT = 1000
BOOT_SEED = 2026


def boot_ci(y, score_list):
    """Stratified bootstrap; with several score vectors, CI of their mean AUROC."""
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rng = np.random.default_rng(BOOT_SEED)
    est = np.empty(N_BOOT)
    for b in range(N_BOOT):
        idx = np.concatenate((rng.choice(pos, len(pos)), rng.choice(neg, len(neg))))
        est[b] = np.mean([roc_auc_score(y[idx], s[idx]) for s in score_list])
    return np.quantile(est, [0.025, 0.975])


def save(rows, name):
    pd.DataFrame(rows).to_csv(RESULTS_DIR / name, index=False)
    print(f"--- {name}")
    print(pd.DataFrame(rows).to_string(index=False))


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def llm_scores(records):
    return np.array([r["confidence"] if r["predicted_attack"] else 1 - r["confidence"]
                     for r in records], dtype=float)


def main():
    cache = pd.read_csv(RESULTS_DIR / "dm_rowlevel_scores.csv")
    y = cache["y_true"].to_numpy()
    if_cols = [cache[f"if_score_seed{s}"].to_numpy() for s in SEEDS]

    # a) bootstrap CIs
    specs = [("D_M", "XGBoost", y, [cache["xgb_score"].to_numpy()])]
    specs += [("D_M", f"Isolation Forest seed {s}", y, [c]) for s, c in zip(SEEDS, if_cols)]
    specs += [("D_M", "Isolation Forest 3-seed mean", y, if_cols),
              ("D_M", "DistilBERT agent", y, [cache["distilbert_score"].to_numpy()])]
    unsw = read_jsonl(LOGS_DIR / "agent_predictions_unswnb15_sample.jsonl")
    specs.append(("UNSW-NB15 500-flow sample", "DistilBERT agent",
                  np.array([r["y_true"] for r in unsw]), [llm_scores(unsw)]))
    rows = []
    for dataset, model, labels, scores in specs:
        lo, hi = boot_ci(labels, scores)
        rows.append(dict(dataset=dataset, model=model, n=len(labels),
                         AUROC=np.mean([roc_auc_score(labels, s) for s in scores]),
                         CI95_low=lo, CI95_high=hi,
                         resamples=N_BOOT, seed=BOOT_SEED))
    save(rows, "v11_bootstrap_ci.csv")

    # b) Phi-3 ablation
    rows = []
    for variant, fname in (("P1_zero_shot", "ablation_P1_zero_shot_nslkdd.jsonl"),
                           ("P2_cot", "ablation_P2_cot_nslkdd.jsonl")):
        recs = read_jsonl(LOGS_DIR / fname)
        subsets = [("all", recs)]
        if variant == "P2_cot":
            subsets.append(("parsed_json_only", [r for r in recs if r["parse_mode"] == "parsed_json"]))
        for subset, rs in subsets:
            labels = np.array([r["y_true"] for r in rs])
            modes = [r["parse_mode"] for r in rs]
            rows.append(dict(variant=variant, subset=subset, n=len(rs),
                             n_attack=int(labels.sum()),
                             AUROC=roc_auc_score(labels, llm_scores(rs)),
                             n_parsed_json=modes.count("parsed_json"),
                             n_fallback_keyword=modes.count("fallback_keyword"),
                             n_fallback_default=modes.count("fallback_default")))
    save(rows, "v11_phi3_auroc.csv")

    # c) operating points
    d_z, d_n, d_m = _load_dm()
    xgb_dm, _, if_dm, _, _, _ = _load_baseline_scores(d_m)
    assert np.allclose(xgb_dm, cache["xgb_score"], atol=1e-6)
    train = _read_local(DATA_DIR / "KDDTrain+.txt")
    normal = train.loc[train["label"] == "normal"]
    prep = joblib.load(CHECKPOINT_DIR / "feature_preprocessor.joblib")
    x = prep.transform(normal[FEATURE_COLUMNS])
    xgb = XGBClassifier()
    xgb.load_model(str(CHECKPOINT_DIR / "xgboost_baseline.json"))
    train_scores = {"XGBoost": (xgb.predict_proba(x)[:, 1], xgb_dm)}
    for s in SEEDS:
        name = "isolation_forest.joblib" if s == 42 else f"isolation_forest_seed{s}.joblib"
        model = joblib.load(CHECKPOINT_DIR / name)
        train_scores[f"Isolation Forest seed {s}"] = (-model.decision_function(x), if_dm[s])
    dedup = pd.read_csv(RESULTS_DIR / "dm_metrics_dedup.csv")
    overall = dedup[dedup["section"] == "overall"].set_index("model")
    yy = d_m["y_true"].to_numpy()
    rows = []
    for model, (tr, ev) in train_scores.items():
        thr = np.quantile(tr, 0.99)
        flag = ev > thr
        rows.append(dict(model=model,
                         oracle_recall_at_FPR_1pct=overall.loc[model, "full_Recall_at_FPR_1pct"],
                         oracle_achieved_FPR=overall.loc[model, "full_achieved_FPR_at_Recall_1pct"],
                         trainnormal_n=len(tr), trainnormal_p99_threshold=thr,
                         trainnormal_FPR_on_train=float((tr > thr).mean()),
                         trainnormal_recall_on_DZ=float(flag[yy == 1].mean()),
                         trainnormal_FPR_on_DN=float(flag[yy == 0].mean())))
    frame = pd.DataFrame(rows)
    mean = frame.iloc[1:].mean(numeric_only=True).to_dict()
    mean["model"] = "Isolation Forest 3-seed mean"
    std = frame.iloc[1:].std(numeric_only=True).to_dict()
    std["model"] = "Isolation Forest 3-seed std"
    rows += [mean, std]
    save(rows, "v11_operating_points.csv")

    # d) dedup robustness table
    keys = ["AUROC", "Recall_at_FPR_1pct"]
    rows = []
    for model, r in overall.iterrows():
        row = dict(model=model, full_n=int(r["full_n_evaluated"]), dedup_n=int(r["dedup_n_evaluated"]))
        for k in keys + ["AUPRC", "Native_FPR"]:
            for p in ("full", "dedup", "delta"):
                row[f"{p}_{k}"] = r[f"{p}_{k}"]
        rows.append(row)
    save(rows, "v11_dedup_table.csv")

    # snmpgetattack composition
    dups = pd.read_csv(RESULTS_DIR / "dz_duplicates.csv")
    snmp = dups[dups["attack_type"] == "snmpgetattack"]
    snmp_all = d_z["label"].to_numpy() == "snmpgetattack"
    is_dup = np.isin(np.arange(len(d_z)), snmp["dz_index"])
    feats = d_z[FEATURE_COLUMNS]
    rows = [dict(
        snmpgetattack_n=int(snmp_all.sum()), exact_duplicates=len(snmp),
        duplicate_of_DN=int(snmp["duplicate_of_dn"].sum()),
        duplicate_of_train=int(snmp["duplicate_of_kddtrain"].sum()),
        non_duplicate_n=int((snmp_all & ~is_dup).sum()),
        unique_dup_rows_all_types=len(dups),
        dup_pct_of_DZ=100 * len(dups) / len(d_z),
        max_abs_delta_AUROC=overall["delta_AUROC"].abs().max(),
        max_abs_delta_recall=overall["delta_Recall_at_FPR_1pct"].abs().max())]
    save(rows, "v11_duplicates_summary.csv")

    # e) Qwen score ties
    qwen = read_jsonl(RESULTS_DIR / "llm_strong_raw.jsonl")
    sc = pd.Series([r["parsed_score"] for r in qwen])
    mode = sc.value_counts().index[0]
    save([dict(n=len(sc), distinct_scores=sc.nunique(), modal_score=mode,
               modal_count=int((sc == mode).sum()))], "v11_qwen_ties.csv")

    # f) latency ratio, read from the saved summary
    lat = pd.read_csv(RESULTS_DIR / "latency_final_summary.csv").set_index("metric")["value"]
    save([dict(ratio_single=lat["ratio_median_headline"], ratio_low=lat["ratio_plausible_low"],
               ratio_high=lat["ratio_plausible_high"],
               llm_over_xgb_batched=lat["llm_single_grand_median_ms"] / lat["xgb_batched_median_ms"])],
         "v11_latency_ratio.csv")


if __name__ == "__main__":
    main()
