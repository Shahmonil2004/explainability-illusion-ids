# Code

## Purpose
Scripts that produce the tables and figures of *The Explainability Illusion*:
evaluation of LLM-based and classical detectors on NSL-KDD label-novel attacks
mixed with normal traffic, with a cross-dataset check on UNSW-NB15.

**No LLM inference is needed to reproduce the results.** All LLM outputs are
cached in `../curated_dataset/` and the scripts reuse them.

## Folder map
| Path | Contents |
|---|---|
| `src/` | Python scripts |
| `checkpoints/` | XGBoost model, Isolation Forest models (seeds 42, 123, 456), NSL-KDD feature preprocessor |
| `setup_workspace.py` | copies the cached results and logs into `results/` and `logs/` here |
| `requirements.txt` | pinned package versions |
| `data/` | (you create) `KDDTrain+.txt`, `KDDTest+.txt` |

## Setup
Python 3.13.17. Run everything from this folder.

    python -m venv .venv
    .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
    pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
    python setup_workspace.py

Download NSL-KDD (https://www.unb.ca/cic/datasets/nsl.html) and place
`KDDTrain+.txt` and `KDDTest+.txt` in `data/`. Then:

    python src/data_prep.py

For UNSW-NB15 only, populate the HuggingFace cache for `Mireu-Lab/unsw-nb15`
once, from a **separate** environment that has `datasets` installed:

    python -c "from datasets import load_dataset; load_dataset('Mireu-Lab/unsw-nb15')"

## Reproducing tables
Run `python src/find_duplicates.py` and `python src/evaluate_dm.py` first.
`evaluate_dm.py` retrains the baselines and overwrites the files in
`checkpoints/`; back them up if you want to keep the released copies.

| Item | Command | Output in `results/` |
|---|---|---|
| Table 1, main D_M results | `python src/score_baselines_dm.py` then `python src/compute_v11_metrics.py` (CIs); seed values: `python src/verify_xgboost.py`, `python src/verify_isolation_forest.py` | `dm_metrics*.csv`, `v11_bootstrap_ci.csv`, `*_seed_sweep.csv` |
| Table 2, same 1,000 flows | `python src/eval_llm_strong.py` then `python src/evaluate_llm_strong_supplement.py` | `llm_strong_metrics.*`, `llm_strong_*operating_points.csv` |
| Table 3, latency | `python src/pool_latency_results.py` (pools saved timings) | `latency_final_summary.csv` |
| Table 4, per-class recall | `python src/evaluate_dm.py` | `dm_per_class_recall.csv` |
| Tables 5 and 6, UNSW-NB15 | `python src/evaluate_dm_unswnb15.py` | `dm_metrics_unswnb15.csv`, `dm_per_class_recall_unswnb15.csv` |
| Tables 7 and 8, deduplication and 99th-percentile thresholds | `python src/compute_v11_metrics.py` | `v11_dedup_table.csv`, `v11_operating_points.csv` |
| Table 9, Phi-3 prompt ablation | `python src/ablation_prompts_nslkdd.py` (cached) | `ablation_nslkdd.csv` |
| Table 10, rationale audit | hand-scored from `logs/agent_cot_examples.json` | — |
| Qwen rationale audit (text) | `python src/audit_llm_strong_rationales.py` | `llm_strong_rationale_*` |

`all_models_seed_summary.csv` is a saved summary; `score_baselines_dm.py`
checks its Isolation Forest values against recomputed ones.

## Reproducing figures
| Figure | Command | Output |
|---|---|---|
| 1, pipeline | `python src/generate_architecture_diagram.py` | `visuals/architecture_diagram.png` |
| 2, D_Z vs D_M | `python src/generate_dz_vs_dm_diagram.py` | `visuals/dz_vs_dm_diagram.png` |
| 3, AUROC and recall bars | `python src/generate_dm_plots_v11.py` | `visuals/dm_metrics_barchart_v11.png` |
| 4, D_M ROC curves | `python src/generate_roc_curves.py` | `visuals/dm_roc_curves.png` |
| 5, same-sample ROC curves | `python src/generate_llm_strong_roc.py` | `results/llm_strong_roc_sample.png` |
| 6, latency vs AUROC | `python src/generate_latency_figure.py` | `visuals/dm_latency_vs_accuracy.png` |
| 7, per-class heatmap | `python src/generate_perclass_heatmap.py` | `visuals/perclass_recall_heatmap.png` |

## Regenerating model outputs (optional, not needed)
`run_llm_strong.py` (Qwen), `ablation_prompts_nslkdd.py` (Phi-3, only for rows
missing from the cache), `agent_experiment.py`, `extend_cot_examples.py`
(DistilBERT and DistilGPT2) and `benchmark_*_latency.py` run models.

- Ollama 0.22.1 (recorded for the Phi-3 run; the version used for the Qwen run was not logged)
- `phi3:mini`: Phi-3 Mini 128k Instruct, Q4_0, weights digest `sha256:633fc5be925f9a484b61d6f9b9a78021eeb462100bd557309f01ba84cac26adf`
- `qwen2.5:7b`: Q4_K_M, manifest digest `sha256:845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e`

## Hardware
AMD Ryzen 5 5600H (6 cores, 12 threads), 13.86 GB RAM, NVIDIA GeForce RTX 3050
Laptop GPU (Phi-3 run: 22 of 33 layers offloaded), Windows 11. Latency numbers
are single-thread CPU; see `logs/latency_environment.txt`. Timings will differ
on other machines.
