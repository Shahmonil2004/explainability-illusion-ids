# Curated data

The raw datasets are **not** included. Get them from their authors and cite them:

- NSL-KDD: https://www.unb.ca/cic/datasets/nsl.html — M. Tavallaee, E. Bagheri,
  W. Lu, A. A. Ghorbani, "A detailed analysis of the KDD CUP 99 data set,"
  IEEE CISDA, 2009. doi:10.1109/CISDA.2009.5356528
- UNSW-NB15: https://research.unsw.edu.au/projects/unsw-nb15-dataset —
  N. Moustafa, J. Slay, "UNSW-NB15: a comprehensive data set for network
  intrusion detection systems," MilCIS, 2015. doi:10.1109/MilCIS.2015.7348942

Row indices are 0-based positions. `kddtest_row_index` is the line in
`KDDTest+.txt`. `test_row_index` is the row in the official UNSW-NB15 test set
(82,332 rows; the HuggingFace copy `Mireu-Lab/unsw-nb15` has train and test
reversed). `y_true`: 1 attack, 0 normal. D_Z: the 3,750 attacks whose label is
absent from KDDTrain+. D_M: D_Z followed by the 9,711 normal test rows.

## ids/
| File | Columns |
|---|---|
| `D_M_row_ids.csv`, `D_Z_row_ids.csv` | `d_m_index` (position in D_M), `kddtest_row_index`, `source` (zero_day or normal), `label`, `y_true` |
| `sample_1000_qwen.csv` | `flow_id`, `d_m_index`, `source`, `source_index` (position within D_Z or the normal set), `y_true`, `label`, `kddtest_row_index` |
| `sample_500_nslkdd_ablation.csv` | Phi-3 ablation sample: `sample_index` (the `index` in the ablation logs), plus the D_M columns |
| `sample_500_unsw.csv` | `sample_index` (the `index` in the UNSW log), `test_row_index`, `attack_cat`, `y_true` |

## logs/
| File | Fields |
|---|---|
| `ablation_P1`…`P4_*.jsonl` | `index`, `y_true`, `predicted_attack`, `confidence` (in the predicted class), `parse_mode` (parsed_json, fallback_keyword, fallback_default), `latency_ms`, `raw_response` |
| `agent_raw_predictions.jsonl` (D_Z), `agent_normal_predictions.jsonl` (normal rows) | DistilBERT agent: `index`, `true_label`, `predicted_attack`, `confidence`, `latency_ms`, `mode` |
| `agent_predictions_unswnb15_sample.jsonl` | as above, with `y_true` and `attack_cat` |
| `agent_cot_examples.json` | DistilGPT2 rationales: `index`, `true_label`, `perception_text` (flow description given to the model), `generated_reasoning`, and timing or protocol fields |
| `latency_environment.txt` | hardware, versions and timing protocol (local paths removed) |

## results/
| File | Columns |
|---|---|
| `dm_rowlevel_scores.csv` | `d_m_index`, `source`, `source_index`, `y_true`, `label`, `xgb_score`, `if_score_seed42/123/456`, `distilbert_score`. Higher means more attack-like |
| `llm_strong_raw.jsonl` | Qwen per flow: `flow_id`, `d_m_index`, `source`, `source_index`, `y_true`, `label`, `raw_text`, `parsed_score` (0–100), `parse_ok`, `latency_sec`, `rationale` |
| `dm_metrics.csv`, `dm_metrics_unswnb15.csv` | per model: row counts, `AUROC`, `AUPRC`, recall at 1% FPR, FPR at the default threshold (`_mean`/`_std` over `n_seeds` for UNSW) |
| `dm_metrics_dedup.csv` | each metric as `full_`, `dedup_`, `delta_`; `section` is overall or per_class |
| `dm_per_class_recall*.csv` | attack type or category, `n_flows`, recall per model, LLM sample size |
| `dz_duplicates.csv` | D_Z rows with feature vectors identical to training or normal test rows, with matched rows and label-conflict flags |
| `v11_bootstrap_ci.csv` | `dataset`, `model`, `n`, `AUROC`, `CI95_low`, `CI95_high`, `resamples`, `seed` |
| `v11_dedup_table.csv` | full and deduplicated metrics per model |
| `v11_duplicates_summary.csv` | duplicate counts and largest metric changes |
| `v11_latency_ratio.csv` | agent to XGBoost latency ratios |
| `v11_operating_points.csv` | oracle recall at 1% FPR, and results at the training-normal 99th-percentile threshold (not held out) |
| `v11_phi3_auroc.csv` | Phi-3 AUROC by variant and parse subset |
| `v11_qwen_ties.csv` | number of distinct Qwen scores and the modal score |
| `ablation_nslkdd.csv` | per prompt variant: AUROC, macro-F1, fallback count, mean latency |
| `all_models_seed_summary.csv`, `*_seed_sweep.csv` | per-seed and summarised baseline metrics |
| `llm_strong_metrics.*`, `llm_strong_*operating_points.csv`, `llm_strong_roc_sample.csv` | 1,000-flow metrics, operating points, ROC grid |
| `llm_strong_rationale_*`, `llm_strong_sample_indices.json` | rationale audit (automated screen) and the sample definition |
| `llm_strong_rationale_manual_review_done.csv` | the 18 flagged cases after manual review: the columns of `llm_strong_rationale_manual_review.csv` plus `manual_verdict` (grounded, partly_grounded, not_grounded, true_facts_wrong_conclusion) and `manual_note`. Reviewed by the authors; not blinded or double-coded |
| `latency_*.csv` | per-call timings (`latency_ms`), batch timings, per-run and pooled summaries |
