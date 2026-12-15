"""Single place for dataset and results paths (see CLAUDE.md).

Scripts never hardcode a path: they call dataset.get_split(name), which
reads the roots below. The raw datasets only exist on Oscar.
"""

from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# Raw public datasets on the Lee Lab shared drive (Oscar only).
ROSE1_ROOT = Path("/files22_lrsresearch/ENG_Lee-Lab_Shared/group/data/public/rose_dataset/ROSE-1")
OCTA500_ROOT = Path("/files22_lrsresearch/ENG_Lee-Lab_Shared/group/data/public/OCTA_500")

# ROSE-1 after CLAHE + median. Tracked in git, so it is relative to the repo.
PREPROCESSED_ROOT = REPO / "data" / "preprocessed"

# Checkpoints and raw outputs (gitignored; real contents only on Oscar).
RESULTS_ROOT = REPO / "results"
