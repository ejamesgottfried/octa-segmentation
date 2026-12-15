"""Re-score the September (unseeded) ROSE-1 ablation checkpoints with today's evaluator.

Why: every seeded rose1_seeds mean came out 0.004 to 0.010 Dice below the September
numbers in reports/rose1_ablation/summary.csv. If re-scoring the September checkpoints
with scripts/evaluate_experiment.py's scoring reproduces the September numbers, the gap
comes from training (code version or environment). If it reproduces the seeded numbers,
the gap came from how September was evaluated.

Reads results/rose1_ablation/<raw|preprocessed>/<variant>/best_model_fold*.pth
(old layout, no config.json). Handles both checkpoint formats: the current
{model_name, model_kwargs, state_dict} dict and older bare state dicts, remapping
legacy layer names with model.remap_legacy_state_dict when needed.

Writes reports/rose1_ablation_rescored/{per_image,summary,comparison}.csv.

Usage (from the repo root):
    python scripts/rescore_september_ablation.py           # on Oscar (GPU or CPU)
    python scripts/rescore_september_ablation.py --smoke   # laptop, synthetic data
"""

import argparse
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from dataset import OCTADataset
from evaluate_experiment import METRICS, fold_number, score_image, summarize
from model import build_model, remap_legacy_state_dict

VARIANTS = ["unet", "attention_unet", "res_unet", "se_unet", "att_res_unet"]
CONDITIONS = {"raw": "rose1_raw", "preprocessed": "rose1_prep"}  # folder -> get_split name
DEFAULT_KWARGS = {"in_channels": 1, "num_classes": 1}


def load_model(path, variant, device):
    """Rebuild a model from either checkpoint format. Returns (model, format_note)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        name, kwargs, state, fmt = ckpt["model_name"], ckpt["model_kwargs"], ckpt["state_dict"], "dict"
    else:  # bare state dict: the folder name says which variant it is
        name, kwargs, state, fmt = variant, DEFAULT_KWARGS, ckpt, "bare"
    assert name == variant, f"{path}: checkpoint says {name}, folder says {variant}"
    model = build_model(name, **kwargs).to(device)
    try:
        model.load_state_dict(state)
    except RuntimeError:
        model.load_state_dict(remap_legacy_state_dict(state))  # pre-ConvBlock layer names
        fmt += "+remapped"
    return model.eval(), fmt


def rescore(results_root, split_fn, device):
    rows = []
    for cond, dataset in CONDITIONS.items():
        _, _, test_imgs, test_masks = split_fn(dataset)
        test_ds = OCTADataset(test_imgs, test_masks, augment=False)
        gts = [test_ds[i][1].numpy().squeeze() for i in range(len(test_ds))]
        for variant in VARIANTS:
            ckpts = sorted((results_root / cond / variant).glob("best_model_fold*.pth"), key=fold_number)
            if not ckpts:
                print(f"MISSING: {cond}/{variant} has no checkpoints", flush=True)
                continue
            all_probs = []
            for ck in ckpts:
                model, fmt = load_model(ck, variant, device)
                with torch.no_grad():
                    probs = [torch.sigmoid(model(x.to(device))).cpu().numpy().squeeze()
                             for x, _ in DataLoader(test_ds, batch_size=1, shuffle=False)]
                all_probs.append(probs)
                base = {"experiment": "rose1_ablation", "config_id": f"{cond}__{variant}",
                        "dataset": dataset, "model": variant, "checkpoint_format": fmt}
                for path, prob, gt in zip(test_imgs, probs, gts):
                    rows.append({**base, "fold": str(fold_number(ck)), "image_id": Path(path).stem,
                                 **score_image(prob, gt)})
            for i, (path, gt) in enumerate(zip(test_imgs, gts)):
                ens = np.mean([p[i] for p in all_probs], axis=0)
                rows.append({**base, "fold": "ens", "image_id": Path(path).stem,
                             **score_image(ens, gt)})
            print(f"{cond}/{variant}: {len(ckpts)} folds ({fmt})", flush=True)
    return pd.DataFrame(rows)


def compare(summary, old_csv, seeds_csv):
    """Side by side: September as reported, September re-scored, seeded mean."""
    s = summary[summary["kind"] == "folds"][["dataset", "model", "dice_mean", "ap_mean"]]
    s = s.rename(columns={"dice_mean": "dice_rescored", "ap_mean": "ap_rescored"})
    if old_csv.exists():
        old = pd.read_csv(old_csv, keep_default_na=False)
        old["dataset"] = old["condition"].map(CONDITIONS)
        old["dice_reported"] = old["dice"].str.split("±").str[0].astype(float)
        s = s.merge(old[["dataset", "model", "dice_reported"]], on=["dataset", "model"], how="left")
    if seeds_csv.exists():
        seeds = pd.read_csv(seeds_csv, keep_default_na=False)
        s = s.merge(seeds[["dataset", "model", "dice_mean"]].rename(columns={"dice_mean": "dice_seeded"}),
                    on=["dataset", "model"], how="left")
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true", help="tiny synthetic run on CPU")
    args = ap.parse_args()

    if args.smoke:
        import rose1_seeds as exp
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "data").mkdir()
            data = exp.make_synthetic_split(tmp / "data")
            tiny = {**DEFAULT_KWARGS, "features": (8, 16, 32, 64)}
            for cond in CONDITIONS:  # fake old layout: one bare and one dict checkpoint
                d = tmp / "res" / cond / "unet"
                d.mkdir(parents=True)
                m = build_model("unet", **tiny)
                torch.save(m.state_dict(), d / "best_model_fold1.pth")
                torch.save({"model_name": "unet", "model_kwargs": tiny,
                            "state_dict": m.state_dict()}, d / "best_model_fold2.pth")
            DEFAULT_KWARGS.update(features=(8, 16, 32, 64))  # bare checkpoints use the tiny model
            df = rescore(tmp / "res", lambda name: data, "cpu")
            print(summarize(df, ["dataset", "model"])[["config_id", "kind", "dice_mean"]])
        print("SMOKE OK")
        return

    from dataset import get_split
    from paths import RESULTS_ROOT
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}", flush=True)
    df = rescore(RESULTS_ROOT / "rose1_ablation", get_split, device)
    out = REPO / "reports" / "rose1_ablation_rescored"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_image.csv", index=False)
    summary = summarize(df, ["dataset", "model"])
    summary.to_csv(out / "summary.csv", index=False)
    comp = compare(summary, REPO / "reports/rose1_ablation/summary.csv",
                   REPO / "reports/rose1_seeds/summary_across_seeds.csv")
    comp.to_csv(out / "comparison.csv", index=False)
    print(comp.round(4).to_string(index=False))
    print(f"wrote {out}/per_image.csv, summary.csv, comparison.csv")


if __name__ == "__main__":
    main()
