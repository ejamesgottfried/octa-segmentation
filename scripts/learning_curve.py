"""Learning curve: how much does test performance improve as we add training images?

Trains res_unet on nested subsets of the training images (for example 10, 25, 50, 100,
200 OCTA-500 6 mm images) and scores every model on the SAME fixed test set. Several
repeats per size, each with a different random subset and seed, give error bars.

Design (why it is built this way):
  - Test set: unchanged (get_split). Validation set: carved ONCE from the training list
    (dataset.fixed_val_split) and reused by every run, so early stopping is judged the
    same way at every size. The rest of the training list is the "pool".
  - Nested subsets (dataset.nested_subset): within a repeat, the 10 images are inside
    the 25, which are inside the 50, ... so a bigger size only adds data.
  - Repeat r uses seed r for init/augmentation at every size, so sizes within a repeat
    are paired (only the data differs), which makes the size-to-size gain less noisy.
  - Equal updates per epoch (run_train_val epoch_size=pool size): a 10-image run sees
    its images ~20 times per epoch, so small sets are not also short of training steps.
  - No k-fold: one model per (size, repeat). Repeats replace folds as the error bar.

Datasets:
  octa500_6mm_lv  primary. Manual GT_LargeVessel, 240 train -> 40 val + 200 pool, 60 test.
                  Same data and architecture as the ARIAS model.
  rose1_raw       secondary, cheap. 30 train -> 6 val + 24 pool, 9 official test images.
Absolute Dice is not comparable between the two datasets; compare curve SHAPES only.

Usage (from the repo root):
    python scripts/learning_curve.py --list-tasks   # print task table, check sbatch --array range
    python scripts/learning_curve.py --smoke        # laptop CPU, synthetic data, under a minute
    python scripts/learning_curve.py --task-id 3    # train one config (this is what SLURM runs)
Then score with:  python scripts/evaluate_experiment.py learning_curve
And plot with:    python scripts/figures/learning_curve.py
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import torch

# ---------------------------------------------------- experiment settings
EXPERIMENT = "learning_curve"     # folder name under results/
MODEL = "res_unet"                # same architecture as the ARIAS model
VAL_SEED = 42                     # fixed validation set, never change once runs exist
DATASETS = {                      # dataset -> validation size, training sizes, repeats
    "octa500_6mm_lv": dict(n_val=40, sizes=[10, 25, 50, 100, 200], repeats=[0, 1, 2]),
    "rose1_raw":      dict(n_val=6,  sizes=[3, 6, 12, 24],         repeats=[0, 1, 2, 3, 4]),
}
TRAIN_KWARGS = dict(num_epochs=100, patience=10, batch_size=4, lr=1e-4)
MODEL_KWARGS = {"in_channels": 1, "num_classes": 1}
# ---------------------------------------------------------------------------


def all_configs():
    """Every (dataset, n_train, repeat), in a fixed order so task ids are stable.
    Largest sizes come first within a dataset, so the slowest tasks start early."""
    out = []
    for ds, spec in DATASETS.items():
        for n in sorted(spec["sizes"], reverse=True):
            for r in spec["repeats"]:
                out.append({"dataset": ds, "n_train": n, "repeat": r})
    return out


def config_id(cfg):
    """Folder-safe name, e.g. 'dataset-octa500_6mm_lv__n_train-010__repeat-0'.
    n_train is zero-padded so folders sort by size."""
    return f"dataset-{cfg['dataset']}__n_train-{cfg['n_train']:03d}__repeat-{cfg['repeat']}"


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        return "unknown"


def select_data(train_imgs, train_masks, n_val, n_train, repeat):
    """Fixed validation set + the nested training subset for this (size, repeat)."""
    from dataset import fixed_val_split, nested_subset
    val_idx, pool_idx = fixed_val_split(len(train_imgs), n_val, seed=VAL_SEED)
    chosen = [pool_idx[i] for i in nested_subset(len(pool_idx), n_train, repeat)]
    pick = lambda xs, idx: [xs[i] for i in idx]  # noqa: E731
    return (pick(train_imgs, chosen), pick(train_masks, chosen),
            pick(train_imgs, val_idx), pick(train_masks, val_idx), len(pool_idx))


def is_done(out_dir):
    return (out_dir / "fold_val_dice.json").exists()


def run_config(cfg, results_root, device, smoke=False, smoke_data=None, force=False):
    from train import run_train_val

    out_dir = results_root / config_id(cfg)
    if is_done(out_dir) and not force:
        print(f"[skip] {config_id(cfg)} already finished", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    spec = DATASETS[cfg["dataset"]]
    if smoke:
        train_imgs, train_masks, test_imgs, test_masks = smoke_data
        n_val = 2
        model_kwargs = {**MODEL_KWARGS, "features": (8, 16, 32, 64)}  # tiny model
        train_kwargs = dict(num_epochs=1, patience=1, batch_size=2, lr=1e-3)
    else:
        from dataset import get_split
        train_imgs, train_masks, test_imgs, test_masks = get_split(cfg["dataset"])
        n_val, model_kwargs, train_kwargs = spec["n_val"], MODEL_KWARGS, TRAIN_KWARGS
    assert len(train_imgs) == len(train_masks) > 0, "empty or mismatched training lists"

    tr_i, tr_m, va_i, va_m, pool_size = select_data(
        train_imgs, train_masks, n_val, cfg["n_train"], cfg["repeat"])
    if not smoke:
        assert pool_size == max(spec["sizes"]), \
            f"pool has {pool_size} images but the largest size is {max(spec['sizes'])}"

    (out_dir / "config.json").write_text(json.dumps({
        "experiment": EXPERIMENT, "config": cfg, "config_id": config_id(cfg),
        "model": MODEL,
        "model_kwargs": {k: list(v) if isinstance(v, tuple) else v for k, v in model_kwargs.items()},
        "train_kwargs": train_kwargs, "epoch_size": pool_size,
        "n_splits": 1,                      # one model per config (no k-fold)
        "n_train": len(tr_i), "n_val": len(va_i), "n_pool": pool_size,
        "n_test": len(test_imgs), "val_seed": VAL_SEED,
        # Image ids only (public datasets), so anyone can check the subsets are nested.
        "train_ids": [Path(p).stem for p in tr_i], "val_ids": [Path(p).stem for p in va_i],
        "git_commit": git_commit(), "host": socket.gethostname(),
        "slurm_job": os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID"),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"), "smoke": smoke,
    }, indent=2))

    t0 = time.time()
    best, epochs = run_train_val(
        tr_i, tr_m, va_i, va_m, model_name=MODEL, model_kwargs=model_kwargs,
        device=device, output_dir=str(out_dir), seed=int(cfg["repeat"]),
        epoch_size=pool_size, **train_kwargs)

    # Written last: its presence is how resumability (and evaluate_experiment) knows
    # the config finished. Same file name as the k-fold scripts on purpose.
    (out_dir / "fold_val_dice.json").write_text(json.dumps({
        "fold_val_dice": [float(best)], "epochs": epochs,
        "minutes": round((time.time() - t0) / 60, 1),
    }, indent=2))
    print(f"[done] {config_id(cfg)} in {(time.time() - t0) / 60:.1f} min", flush=True)


def smoke():
    """Train 2 tiny sizes x 2 repeats on synthetic data, score them with
    evaluate_experiment.py, and draw the figure, so the whole chain is checked."""
    import evaluate_experiment as ev
    from rose1_seeds import make_synthetic_split
    sys.path.insert(0, str(REPO / "scripts" / "figures"))
    import importlib
    fig = importlib.import_module("learning_curve_fig")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "data").mkdir()
        data = make_synthetic_split(tmp / "data", n_train=8, n_test=2)
        results = tmp / "results" / EXPERIMENT
        cfgs = [{"dataset": "rose1_raw", "n_train": n, "repeat": r}
                for n in (3, 6) for r in (0, 1)]
        for cfg in cfgs:
            run_config(cfg, results, "cpu", smoke=True, smoke_data=data)
        # Nested check: the 3-image subset must sit inside the 6-image subset.
        ids = {c["n_train"]: json.loads((results / config_id(c) / "config.json").read_text())
               for c in cfgs if c["repeat"] == 0}
        assert set(ids[3]["train_ids"]) <= set(ids[6]["train_ids"]), "subsets not nested"
        assert not set(ids[6]["train_ids"]) & set(ids[6]["val_ids"]), "train/val overlap"
        out = ev.evaluate_experiment(results, tmp / "reports", lambda name: data, "cpu")
        fig.make_figure(out["per_image.csv"], tmp / "figures")
    print("SMOKE OK", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task-id", type=int, help="run one config (SLURM_ARRAY_TASK_ID)")
    ap.add_argument("--list-tasks", action="store_true", help="print task table and exit")
    ap.add_argument("--smoke", action="store_true", help="tiny synthetic run on CPU")
    ap.add_argument("--force", action="store_true", help="retrain finished configs")
    args = ap.parse_args()

    configs = all_configs()
    if args.list_tasks:
        for i, cfg in enumerate(configs):
            print(f"{i:3d}  {config_id(cfg)}")
        print(f"{len(configs)} tasks  ->  #SBATCH --array=0-{len(configs) - 1}%8")
        return
    if args.smoke:
        return smoke()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}  experiment: {EXPERIMENT}  model: {MODEL}", flush=True)
    results_root = REPO / "results" / EXPERIMENT
    todo = [configs[args.task_id]] if args.task_id is not None else configs
    for cfg in todo:
        run_config(cfg, results_root, device, force=args.force)


if __name__ == "__main__":
    main()
