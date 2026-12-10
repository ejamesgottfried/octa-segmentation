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

# ARIAS (private lab cohort, Oscar only). Claude never reads these files; see CLAUDE.md.
ARIAS_ROOT = Path("/oscar/data/jlee123/procdata/adp/22-retina-arias-y1")
ARIAS_SCAN_DIR = ARIAS_ROOT / "A-segment"      # one folder per subject, .h5 volumes inside

# Every ARIAS output (masks, projections, per-scan tables) goes under private/, which
# is gitignored, so `git add -A` can never pick it up. Only aggregates go to reports/.
ARIAS_OUT_ROOT = REPO / "private" / "arias_out"

# Derived copies of public images made by the code (e.g. 3 mm resized to 15 um/px).
# Lives under results/, so it stays on Oscar.
CACHE_ROOT = RESULTS_ROOT / "cache"
