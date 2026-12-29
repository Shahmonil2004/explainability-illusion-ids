# The Explainability Illusion: code and curated data

Author: Monil Shah

Code and curated data for the paper "The Explainability Illusion: Evidence from Language-Model Agents for Zero-Day Network Intrusion Detection". We test a DistilBERT NLI agent, Qwen2.5:7b and Phi-3-mini against XGBoost and Isolation Forest on NSL-KDD and UNSW-NB15, and audit the agents' written rationales.

## What is in this repository

- [code/](code/README.md): scripts, baseline checkpoints and steps to reproduce the tables and figures.
- [curated_dataset/](curated_dataset/DATA_README.md): row identifiers, cached model outputs and result files.

## Quick start

No model inference is needed: the language-model outputs are cached. You need Python 3.13 and the NSL-KDD files `KDDTrain+.txt` and `KDDTest+.txt`.

Run these from the `code/` folder, and copy the two NSL-KDD files into `code/data/` after the second command.

```
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python setup_workspace.py
python src/data_prep.py
python src/compute_v11_metrics.py
```

The last command recomputes the bootstrap confidence intervals, deduplication check and operating points into `code/results/`. See [code/README.md](code/README.md) for every table and figure.

## Data sources

NSL-KDD and UNSW-NB15 are not redistributed here. Get them from the original providers and cite them:

- NSL-KDD: https://www.unb.ca/cic/datasets/nsl.html. M. Tavallaee, E. Bagheri, W. Lu, A. A. Ghorbani, "A detailed analysis of the KDD CUP 99 data set," IEEE CISDA, 2009. doi:10.1109/CISDA.2009.5356528
- UNSW-NB15: https://research.unsw.edu.au/projects/unsw-nb15-dataset. N. Moustafa, J. Slay, "UNSW-NB15: a comprehensive data set for network intrusion detection systems," MilCIS, 2015. doi:10.1109/MilCIS.2015.7348942

## License

- Code (`code/`): MIT, see [LICENSE](LICENSE).
- Curated data (`curated_dataset/`): CC BY 4.0, see [curated_dataset/LICENSE](curated_dataset/LICENSE).

## Citation

Citation details will be added after publication.
