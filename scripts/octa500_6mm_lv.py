"""Train the OCTA-500 6 mm large-vessel res_unet that segments ARIAS (deck pipeline A, step 1).

OCTA-500 6 mm (6 mm / 400 px = 15 um/px) has hand-traced large-vessel labels and almost
the same field of view as ARIAS (about 5.9 mm), so it is the training source for ARIAS.
Grid: 2 training sets x res_unet x seeds {0, 1, 2} = 6 tasks, 5 folds each
(KFold random_state=42). Both training sets are scored on the SAME fixed 60-image
6 mm test set (train_test_split random_state=42).

  tasks 0-2  octa500_6mm_lv      6 mm only (240 training images). Run these first.
  tasks 3-5  octa500_6mm3mm_lv   6 mm + 160 3 mm training images resized to 15 um/px
                                 (deck slide 6, optional; submit later with --array=3-5)

The fold ensemble of seed 0 on the chosen training set is the deployed ARIAS model
(scripts/arias_segment.py). Test-set scoring is scripts/evaluate_experiment.py.

Usage (from the repo root):
    python scripts/octa500_6mm_lv.py --list-tasks   # print task table
    python scripts/octa500_6mm_lv.py --smoke        # laptop CPU, synthetic data, under a minute
    python scripts/octa500_6mm_lv.py --task-id 0    # train one config (this is what SLURM runs)
"""

import argparse
import itertools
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

import numpy as np
import torch

# ---------------------------------------------------- experiment settings
EXPERIMENT = "octa500_6mm_lv"     # folder name under results/
GRID = {                          # every combination becomes one task (2 x 1 x 3 = 6)
    # names understood by dataset.get_split(); keep this order so task ids stay stable
    "dataset": ["octa500_6mm_lv", "octa500_6mm3mm_lv"],
    "model": ["res_unet"],
    "seed": [0, 1, 2],
}
N_SPLITS = 5
TRAIN_KWARGS = dict(num_epochs=100, patience=10, batch_size=4, lr=1e-4)
MODEL_KWARGS = {"in_channels": 1, "num_classes": 1}
# ---------------------------------------------------------------------------


def all_configs():
    """Every grid combination, in a fixed order so task ids are stable."""
    keys = list(GRID)
    return [dict(zip(keys, values)) for values in itertools.product(*GRID.values())]


def config_id(cfg):
    """Folder-safe name for a config, e.g. 'dataset-octa500_6mm_lv__model-res_unet__seed-0'."""
    return "__".join(f"{k}-{v}" for k, v in cfg.items())


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        return "unknown"


def make_synthetic_split(root, n_train=6, n_test=2, size=64):
    """Tiny fake vessel images so --smoke can exercise the full pipeline on a CPU."""
    import cv2
    rng = np.random.default_rng(0)
    paths = {k: [] for k in ("train_imgs", "train_masks", "test_imgs", "test_masks")}
    for split, n in (("train", n_train), ("test", n_test)):
        for i in range(n):
            mask = np.zeros((size, size), np.uint8)
            for _ in range(4):  # a few random lines stand in for vessels
                p1, p2 = rng.integers(0, size, 2), rng.integers(0, size, 2)
                cv2.line(mask, tuple(map(int, p1)), tuple(map(int, p2)), 255, 2)
            img = np.clip(mask * 0.6 + rng.normal(60, 20, mask.shape), 0, 255).astype(np.uint8)
            ip, mp = root / f"{split}_img_{i}.png", root / f"{split}_mask_{i}.png"
            cv2.imwrite(str(ip), img)
            cv2.imwrite(str(mp), mask)
            paths[f"{split}_imgs"].append(ip)
            paths[f"{split}_masks"].append(mp)
    return paths["train_imgs"], paths["train_masks"], paths["test_imgs"], paths["test_masks"]


def check_inputs(train_imgs, train_masks, test_imgs, test_masks):
    """Fail fast, before any GPU time: files exist, sizes match and are divisible by 16."""
    import cv2
    for p in (train_imgs[0], train_masks[0], train_imgs[-1], train_masks[-1],
              test_imgs[0], test_masks[0]):
        assert Path(p).exists(), f"missing {p}"
    shapes = {cv2.imread(str(p), cv2.IMREAD_GRAYSCALE).shape
              for p in (train_imgs[0], train_imgs[-1], test_imgs[0])}
    assert len(shapes) == 1, f"mixed image sizes {shapes}: batches need one size"
    h, w = shapes.pop()
    assert h % 16 == 0 and w % 16 == 0, f"{h}x{w} not divisible by 16"
    print(f"inputs ok: {len(train_imgs)} train, {len(test_imgs)} test, {h}x{w}", flush=True)


def is_done(out_dir):
    return (out_dir / "fold_val_dice.json").exists()


def run_config(cfg, results_root, device, smoke=False, smoke_dir=None, force=False):
    from train import run_kfold

    out_dir = results_root / config_id(cfg)
    if is_done(out_dir) and not force:
        print(f"[skip] {config_id(cfg)} already finished", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    if smoke:
        data = make_synthetic_split(smoke_dir)
        model_kwargs = {**MODEL_KWARGS, "features": (8, 16, 32, 64)}  # tiny model
        train_kwargs = dict(num_epochs=1, patience=1, batch_size=2, lr=1e-3)
        n_splits = 2
    else:
        from dataset import get_split
        data = get_split(cfg["dataset"])
        model_kwargs, train_kwargs, n_splits = MODEL_KWARGS, TRAIN_KWARGS, N_SPLITS

    train_imgs, train_masks, test_imgs, test_masks = data
    assert len(train_imgs) == len(train_masks) > 0, "empty or mismatched training lists"
    check_inputs(train_imgs, train_masks, test_imgs, test_masks)

    (out_dir / "config.json").write_text(json.dumps({
        "experiment": EXPERIMENT, "config": cfg, "config_id": config_id(cfg),
        "model_kwargs": {k: list(v) if isinstance(v, tuple) else v for k, v in model_kwargs.items()},
        "train_kwargs": train_kwargs, "n_splits": n_splits,
        "n_train": len(train_imgs), "n_test": len(test_imgs),
        "git_commit": git_commit(), "host": socket.gethostname(),
        "slurm_job": os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID"),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"), "smoke": smoke,
    }, indent=2))

    t0 = time.time()
    # seed= makes run_kfold seed each fold (init, shuffling, augmentation).
    fold_scores = run_kfold(
        train_imgs, train_masks, test_imgs, test_masks,
        model_name=cfg["model"], model_kwargs=model_kwargs,
        n_splits=n_splits, device=device, output_dir=str(out_dir),
        seed=int(cfg["seed"]), **train_kwargs)

    # Written last: its presence is how resumability knows the config finished.
    (out_dir / "fold_val_dice.json").write_text(json.dumps({
        "fold_val_dice": [float(s) for s in fold_scores],
        "minutes": round((time.time() - t0) / 60, 1),
    }, indent=2))
    print(f"[done] {config_id(cfg)} in {(time.time() - t0) / 60:.1f} min", flush=True)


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
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "data").mkdir()
            run_config(configs[0], tmp / "results", "cpu", smoke=True, smoke_dir=tmp / "data")
        print("SMOKE OK", flush=True)
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}  experiment: {EXPERIMENT}", flush=True)
    results_root = REPO / "results" / EXPERIMENT
    todo = [configs[args.task_id]] if args.task_id is not None else configs
    for cfg in todo:
        run_config(cfg, results_root, device, force=args.force)


if __name__ == "__main__":
    main()
