"""Copy the cached results and logs from ../curated_dataset into this folder,
which is the layout the scripts in src/ expect. Run once: python setup_workspace.py"""
import shutil
from pathlib import Path

CODE = Path(__file__).parent
CURATED = CODE.parent / "curated_dataset"

for name in ("results", "logs"):
    shutil.copytree(CURATED / name, CODE / name, dirs_exist_ok=True)
for name in ("data", "visuals/figure_data"):
    (CODE / name).mkdir(parents=True, exist_ok=True)
print("Workspace ready. Put KDDTrain+.txt and KDDTest+.txt in data/ (see README.md).")
