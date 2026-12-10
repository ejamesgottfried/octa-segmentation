"""Evaluate every finished config of an experiment on its held-out test set.

For each config folder under results/<experiment>/ that has fold_val_dice.json, this
loads each fold checkpoint, predicts the test images, and scores them per image at
threshold 0.5. It also scores the fold ensemble (mean of the fold probability maps).
Follows the evaluate-run skill (.claude/skills/evaluate-run/SKILL.md).

Outputs (also copied to reports/<experiment>/, which is tracked in git):
    per_image.csv            one row per test image per fold per config (long format)
    summary.csv              per config: mean and SD across folds of per-fold test means,
                             plus the fold-ensemble row
    summary_across_seeds.csv only if the grid has a "seed" key: per variant (all grid
                             keys except seed), the spread split into folds and seeds

Usage (from the repo root):
    python scripts/evaluate_experiment.py rose1_seeds      # on Oscar, GPU or CPU
    python scripts/evaluate_experiment.py --smoke          # laptop, synthetic data, < 1 min
"""

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader

from dataset import OCTADataset
from evaluate import auprc, dice, iou, precision, sensitivity, specificity
from model import build_model

THRESHOLD = 0.5  # fixed; never tuned on the test set
METRICS = ["dice", "iou", "sensitivity", "specificity", "precision", "ap", "auprc_trapz"]


def fold_number(path):
    """'best_model_fold3.pth' -> 3 (so fold 10 sorts after fold 9)."""
    return int(path.stem.replace("best_model_fold", ""))


def predict_probs(ckpt_path, test_ds, device):
    """Probability maps (sigmoid of the logits) for every test image, as (H, W) arrays."""
    ckpt = torch.load(ckpt_path, map_location=device)
    model = build_model(ckpt["model_name"], **ckpt["model_kwargs"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    probs = []
    with torch.no_grad():
        for images, _ in DataLoader(test_ds, batch_size=1, shuffle=False):
            probs.append(torch.sigmoid(model(images.to(device))).cpu().numpy().squeeze())
    return probs


def score_image(prob, gt):
    """All metrics for one image. A metric that cannot be computed (for example
    precision when nothing is predicted) becomes NaN and its error goes in `note`."""
    pred = (prob > THRESHOLD).astype(np.uint8)
    gt = (gt > 0).astype(np.uint8)
    row, notes = {}, []
    fns = {"dice": lambda: dice(pred, gt), "iou": lambda: iou(pred, gt),
           "sensitivity": lambda: sensitivity(pred, gt),
           "specificity": lambda: specificity(pred, gt),
           "precision": lambda: precision(pred, gt),
           # ap is the AUPRC to report; auprc_trapz is the old number, kept for continuity.
           "ap": lambda: average_precision_score(gt.ravel(), prob.ravel()),
           "auprc_trapz": lambda: auprc(prob, gt)}
    for name, fn in fns.items():
        try:
            row[name] = float(fn())
        except Exception as e:  # noqa: BLE001  (record, never drop the row)
            row[name] = np.nan
            notes.append(f"{name}: {e}")
    row["note"] = "; ".join(notes)
    return row


def evaluate_config(cfg_dir, split_fn, device):
    """Per-image rows for one finished config (every fold, plus the ensemble)."""
    info = json.loads((cfg_dir / "config.json").read_text())
    grid = info["config"]
    if "arias" in str(grid.get("dataset", "")).lower():
        sys.exit("ARIAS has no ground truth and its own pipeline; not evaluated here.")

    _, _, test_imgs, test_masks = split_fn(grid["dataset"])
    print(f"{info['config_id']}: {len(test_imgs)} test images", flush=True)
    assert len(test_imgs) == info["n_test"], \
        f"found {len(test_imgs)} test images, config.json says {info['n_test']}"

    test_ds = OCTADataset(test_imgs, test_masks, augment=False)
    gts = [test_ds[i][1].numpy().squeeze() for i in range(len(test_ds))]
    base = {"experiment": info["experiment"], "config_id": info["config_id"], **grid}

    rows, all_probs = [], []
    ckpts = sorted(cfg_dir.glob("best_model_fold*.pth"), key=fold_number)
    assert len(ckpts) == info["n_splits"], f"{len(ckpts)} checkpoints, expected {info['n_splits']}"
    for ckpt in ckpts:
        probs = predict_probs(ckpt, test_ds, device)
        all_probs.append(probs)
        for path, prob, gt in zip(test_imgs, probs, gts):
            rows.append({**base, "fold": str(fold_number(ckpt)), "image_id": Path(path).stem,
                         **score_image(prob, gt), "git_commit": info["git_commit"]})

    # Fold ensemble: average the k probability maps, then threshold once.
    for i, (path, gt) in enumerate(zip(test_imgs, gts)):
        ens = np.mean([p[i] for p in all_probs], axis=0)
        rows.append({**base, "fold": "ens", "image_id": Path(path).stem,
                     **score_image(ens, gt), "git_commit": info["git_commit"]})
    return rows


def summarize(per_image, grid_keys):
    """Per config: mean and SD across folds of the per-fold test means, and the ensemble."""
    df = per_image.copy()
    df[METRICS] = df[METRICS].astype(float)
    keys = ["config_id"] + grid_keys
    folds = df[df["fold"] != "ens"].groupby(keys + ["fold"])[METRICS].mean().reset_index()
    out = []
    for vals, g in folds.groupby(keys):
        row = dict(zip(keys, vals), kind="folds", n=len(g))
        for m in METRICS:
            row[f"{m}_mean"], row[f"{m}_sd"] = g[m].mean(), g[m].std(ddof=1)
        out.append(row)
    ens = df[df["fold"] == "ens"].groupby(keys)[METRICS].mean().reset_index()
    for _, r in ens.iterrows():
        row = {k: r[k] for k in keys}
        row.update(kind="ens", n=1)
        for m in METRICS:
            row[f"{m}_mean"], row[f"{m}_sd"] = r[m], np.nan
        out.append(row)
    return pd.DataFrame(out).sort_values(keys + ["kind"])


def summarize_across_seeds(per_image, grid_keys):
    """Per variant (grid keys minus seed), how much the test mean moves across runs.

    One "run" = one fold model of one seed; its score = mean over the test images.
      mean             mean over all runs (folds x seeds)
      sd_all_runs      SD over all runs: the error bar to show, and say so in the caption
      sd_folds         average, over seeds, of the SD across that seed's folds
                       (what the old fold-only error bars measured)
      sd_seeds         SD of the per-seed means (training randomness on its own)
      ens_mean/ens_sd  fold-ensemble score, mean and SD across seeds
    """
    df = per_image.copy()
    df[METRICS] = df[METRICS].astype(float)
    keys = [k for k in grid_keys if k != "seed"]
    runs = df[df["fold"] != "ens"].groupby(keys + ["seed", "fold"])[METRICS].mean().reset_index()
    ens = df[df["fold"] == "ens"].groupby(keys + ["seed"])[METRICS].mean().reset_index()
    out = []
    for vals, g in runs.groupby(keys):
        vals = vals if isinstance(vals, tuple) else (vals,)
        row = dict(zip(keys, vals), n_seeds=g["seed"].nunique(), n_runs=len(g))
        e = ens
        for k, v in zip(keys, vals):
            e = e[e[k] == v]
        for m in METRICS:
            per_seed = g.groupby("seed")[m]
            row[f"{m}_mean"] = g[m].mean()
            row[f"{m}_sd_all_runs"] = g[m].std(ddof=1)
            row[f"{m}_sd_folds"] = per_seed.std(ddof=1).mean()
            row[f"{m}_sd_seeds"] = per_seed.mean().std(ddof=1)
            row[f"{m}_ens_mean"] = e[m].mean()
            row[f"{m}_ens_sd"] = e[m].std(ddof=1)
        out.append(row)
    return pd.DataFrame(out).sort_values(keys)


def evaluate_experiment(results_root, report_dir, split_fn, device):
    cfg_dirs = sorted(d for d in results_root.iterdir()
                      if (d / "fold_val_dice.json").exists())
    unfinished = sorted(d.name for d in results_root.iterdir()
                        if d.is_dir() and not (d / "fold_val_dice.json").exists())
    print(f"{len(cfg_dirs)} finished configs under {results_root}", flush=True)
    if unfinished:
        print(f"NOTE: {len(unfinished)} unfinished configs skipped: {unfinished}", flush=True)
    if not cfg_dirs:
        sys.exit("nothing to evaluate")

    rows = []
    for d in cfg_dirs:
        rows += evaluate_config(d, split_fn, device)
    per_image = pd.DataFrame(rows)
    grid_keys = list(json.loads((cfg_dirs[0] / "config.json").read_text())["config"])

    report_dir.mkdir(parents=True, exist_ok=True)
    outputs = {"per_image.csv": per_image, "summary.csv": summarize(per_image, grid_keys)}
    if "seed" in grid_keys:
        outputs["summary_across_seeds.csv"] = summarize_across_seeds(per_image, grid_keys)
    for name, table in outputs.items():
        table.to_csv(results_root / name, index=False)
        shutil.copy(results_root / name, report_dir / name)
        print(f"wrote {report_dir / name} ({len(table)} rows)", flush=True)
    n_bad = (per_image["note"] != "").sum()
    if n_bad:
        print(f"NOTE: {n_bad} rows have a metric that could not be computed (see 'note')")
    return outputs


def smoke():
    """Train 2 tiny seeds with rose1_seeds.py's smoke settings, then evaluate them."""
    sys.path.insert(0, str(REPO / "scripts"))
    import rose1_seeds as exp

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "data").mkdir()
        data = exp.make_synthetic_split(tmp / "data")
        results = tmp / "results" / exp.EXPERIMENT
        for cfg in exp.all_configs()[:2]:  # same dataset and model, seeds 0 and 1
            exp.run_config(cfg, results, "cpu", smoke=True, smoke_dir=tmp / "data")
        out = evaluate_experiment(results, tmp / "reports", lambda name: data, "cpu")
        print(out["summary_across_seeds.csv"][["model", "n_seeds", "n_runs", "dice_mean",
                                               "dice_sd_all_runs", "dice_sd_seeds"]])
    print("SMOKE OK", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("experiment", nargs="?", help="folder name under results/")
    ap.add_argument("--smoke", action="store_true", help="tiny synthetic run on CPU")
    args = ap.parse_args()
    if args.smoke:
        return smoke()
    if not args.experiment:
        ap.error("give an experiment name, e.g. rose1_seeds")

    from dataset import get_split
    from paths import RESULTS_ROOT
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}", flush=True)
    evaluate_experiment(RESULTS_ROOT / args.experiment, REPO / "reports" / args.experiment,
                        get_split, device)


if __name__ == "__main__":
    main()
