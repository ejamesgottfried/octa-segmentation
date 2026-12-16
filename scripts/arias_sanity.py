"""Sanity checks for ARIAS vessel masks, which have no ground truth (deck slide 7).

Run after scripts/arias_segment.py. Three checks, none of which looks at group labels:

1. Vessel amount. Compare each scan's vessel fraction with the OCTA-500 6 mm large-vessel
   reference: the hand labels (about 8%) AND what the same model predicts on the 6 mm
   test set. Scans below half or above double the label mean are flagged. If the model
   already over- or under-segments on OCTA-500, the ARIAS shift should be judged
   against its own OCTA-500 prediction, not the labels.
2. Left vs right eye. For subjects with two usable scans: ICC(1,1), Pearson r and
   mean absolute difference per metric. ICC(1,1) is the one-way version, which treats
   the two eyes as interchangeable (right when eye order is arbitrary, e.g. e1/e2).
Also: Spearman correlation of vessel fraction with the device quality numbers (SNR,
   per-B-scan quality), since a mask that tracks quality would confound group comparisons.
3. Blinded visual rating. A random sample of scans is copied to blinded/ with codes
   B01, B02, ... and a blank rating sheet. The code -> scan key is in a separate
   key_PRIVATE.csv: rate first, open the key after.

Outputs:
    reports/arias_lv/<tag>/sanity_summary.csv   aggregates only (tracked, safe to commit)
    reports/arias_lv/<tag>/lr_agreement.csv     aggregates only (tracked, safe to commit)
    private/arias_out/<tag>/flags.csv           per-scan flags (private, Oscar only)
    private/arias_out/<tag>/blinded/            images + rating_sheet.csv (private)
    private/arias_out/<tag>/key_PRIVATE.csv     blinded code -> scan id (private)

Usage (from the repo root):
    python scripts/arias_sanity.py                          # default tag, with OCTA-500 reference
    python scripts/arias_sanity.py --tag 6mm_res_unet_seed0 --n-blind 15
    python scripts/arias_sanity.py --exclude-csv private/arias_subjects_deid.csv
    python scripts/arias_segment.py --smoke                 # smoke test covers this script too
"""

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

import cv2
import numpy as np
import pandas as pd

METRICS = ["vessel_fraction", "length_density_mm_inv", "mean_caliber_um", "vessel_area_mm2"]
MAX_SLAB_EMPTY = 0.2   # more than 20% of pixels outside the ILM..OPL slab: layer seg failed
BLIND_SEED = 0


def icc_1_1(a, b):
    """One-way random-effects ICC(1,1) for pairs (a_i, b_i), Shrout and Fleiss 1979.
    MSB = between-subject mean square, MSW = within-subject mean square, k = 2."""
    x = np.column_stack([a, b]).astype(float)
    n, k = x.shape
    if n < 3:
        return float("nan")
    grand = x.mean()
    msb = k * ((x.mean(axis=1) - grand) ** 2).sum() / (n - 1)
    msw = ((x - x.mean(axis=1, keepdims=True)) ** 2).sum() / (n * (k - 1))
    return float((msb - msw) / (msb + (k - 1) * msw))


def octa500_reference(model_dir, device="cpu"):
    """Vessel fraction of the OCTA-500 6 mm large-vessel labels (all 300 images), and of
    the model's own ensemble prediction on the 60 test images (never used for training)."""
    import arias
    from dataset import get_split
    tr_i, tr_m, te_i, te_m = get_split("octa500_6mm_lv")
    gt = [(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > 127).mean() for p in list(tr_m) + list(te_m)]
    models, _ = arias.load_fold_models(model_dir, device)
    pred = []
    for p in te_i:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        pred.append((arias.predict_ensemble(models, img, device) > arias.THRESHOLD).mean())
    return {"gt_mean": float(np.mean(gt)), "gt_sd": float(np.std(gt, ddof=1)), "gt_n": len(gt),
            "pred_test_mean": float(np.mean(pred)), "pred_test_sd": float(np.std(pred, ddof=1)),
            "pred_test_n": len(pred)}


def blinded_pack(out, df, n_blind):
    """Copy a random sample (image | overlay, side by side, 2x) to blinded/B01.png ..."""
    bdir = out / "blinded"
    if (bdir / "rating_sheet.csv").exists():
        # Never overwrite a pack that may already hold ratings. Delete or rename the
        # blinded/ folder yourself if you really want a fresh one.
        print(f"[keep] {bdir} already exists; not regenerating the blinded pack", flush=True)
        return len(list(bdir.glob("B*.png")))
    bdir.mkdir(exist_ok=True)
    rng = np.random.default_rng(BLIND_SEED)
    ids = sorted(df["scan_id"])
    pick = rng.choice(ids, size=min(n_blind, len(ids)), replace=False)
    key = []
    for i, sid in enumerate(pick, 1):
        code = f"B{i:02d}"
        img = cv2.cvtColor(cv2.imread(str(out / "input15" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE),
                           cv2.COLOR_GRAY2BGR)
        ov = cv2.imread(str(out / "overlay" / f"{sid}.png"))
        both = np.hstack([img, np.full((img.shape[0], 8, 3), 255, np.uint8), ov])
        both = cv2.resize(both, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(bdir / f"{code}.png"), both)
        key.append({"code": code, "scan_id": sid})
    pd.DataFrame(key).to_csv(out / "key_PRIVATE.csv", index=False)
    pd.DataFrame({"code": [k["code"] for k in key], "rating_1to5": "",
                  "missed_large_vessels_yn": "", "false_vessels_yn": "", "notes": ""}
                 ).to_csv(bdir / "rating_sheet.csv", index=False)
    (bdir / "HOW_TO_RATE.txt").write_text(
        "Left: model input (15 um/px). Right: predicted vessels in orange.\n"
        "Rate each image before opening key_PRIVATE.csv.\n"
        "5 = looks like a careful hand tracing of the large vessels\n"
        "4 = small gaps or a few false bits\n"
        "3 = main arcades traced, clear gaps or false positives\n"
        "2 = large parts missed or wrong\n"
        "1 = unusable (noise, blank, or the image itself is broken)\n")
    return len(key)


def run(out, reports_dir, n_blind=15, reference=None, exclude_subjects=()):
    out = Path(out)
    df = pd.read_csv(out / "per_scan.csv", keep_default_na=False)
    rows = []

    def add(check, metric, value, note=""):
        rows.append({"check": check, "metric": metric, "value": value, "note": note})

    # ---- which scans are usable
    df["flag_error"] = df["error"] != ""
    ok = ~df["flag_error"]
    for m in METRICS + ["slab_empty_frac"]:
        df.loc[ok, m] = pd.to_numeric(df.loc[ok, m])
    df["flag_slab"] = ok & (df["slab_empty_frac"].where(ok, 0).astype(float) > MAX_SLAB_EMPTY)
    df["flag_excluded"] = df["subject"].isin(set(exclude_subjects))
    df["flag_id_mismatch"] = df["id_mismatch"].astype(str).str.lower() == "true"
    df["usable"] = ok & ~df["flag_slab"] & ~df["flag_excluded"]
    use = df[df["usable"]].copy()
    for m in METRICS:
        use[m] = use[m].astype(float)
    import subprocess
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                         cwd=REPO, text=True).strip()
    except Exception:
        commit = "unknown"
    add("provenance", "git_commit", commit, f"segmentation config: {out.name}/config.json")
    add("inventory", "n_scans", len(df))
    add("inventory", "n_subjects", df["subject"].nunique())
    add("inventory", "n_errors", int(df["flag_error"].sum()))
    add("inventory", "n_slab_failed", int(df["flag_slab"].sum()),
        f"over {MAX_SLAB_EMPTY:.0%} of pixels outside ILM..OPL")
    add("inventory", "n_excluded_by_table", int(df["flag_excluded"].sum()))
    add("inventory", "n_id_mismatch_flags", int(df["flag_id_mismatch"].sum()),
        "file name holds another study code; check by hand")
    add("inventory", "n_usable_scans", len(use))
    add("inventory", "n_usable_subjects", use["subject"].nunique())
    add("inventory", "eye_from_metadata", int((use["eye_source"] != "file order").sum()),
        "others are e1/e2 by file order")

    # ---- 1. vessel amount
    vf = use["vessel_fraction"]
    for stat in ("mean", "std", "min", "median", "max"):
        add("vessel_amount", f"arias_vessel_fraction_{stat}", float(getattr(vf, stat)()))
    ref_mean = 0.08
    if reference:
        for k, v in reference.items():
            add("vessel_amount", f"octa500_{k}", v)
        ref_mean = reference["gt_mean"]
    lo, hi = ref_mean / 2, ref_mean * 2
    df["flag_fraction"] = df["usable"] & ~pd.to_numeric(df["vessel_fraction"], errors="coerce"
                                                       ).between(lo, hi)
    add("vessel_amount", "n_outside_half_to_double", int(df["flag_fraction"].sum()),
        f"range {lo:.3f} to {hi:.3f} ({'OCTA-500 label mean' if reference else 'assumed 8%'})")
    for m in METRICS[1:]:
        add("vessel_amount", f"arias_{m}_mean", float(use[m].mean()))
        add("vessel_amount", f"arias_{m}_sd", float(use[m].std()))

    # ---- 1b. does the vessel amount just track image quality? (Spearman, aggregate)
    # A strong correlation would mean group differences could be quality differences,
    # so quality must go in the later group model as a covariate.
    for q in ("snr_ang", "snr", "bscan_quality_mean"):
        if q in use.columns:
            qv = pd.to_numeric(use[q], errors="coerce")
            ok_q = qv.notna()
            if ok_q.sum() >= 5:
                rho = use.loc[ok_q, "vessel_fraction"].rank().corr(qv[ok_q].rank())
                # NaN here means the quality number is constant (nothing to correlate with)
                add("quality", f"spearman_vessel_fraction_vs_{q}", float(rho),
                    f"n={int(ok_q.sum())}, distinct values={qv[ok_q].nunique()}; "
                    "scan level, eyes not clustered by subject")

    # ---- 2. left vs right eye
    counts = use.groupby("subject")["scan_id"].count()
    pairs = use[use["subject"].isin(counts[counts == 2].index)].sort_values(["subject", "eye"])
    lr = []
    for m in METRICS:
        a = pairs.groupby("subject")[m].nth(0).to_numpy()
        b = pairs.groupby("subject")[m].nth(1).to_numpy()
        n = len(a)
        r = float(np.corrcoef(a, b)[0, 1]) if n >= 3 else float("nan")
        mad = float(np.mean(np.abs(a - b))) if n else float("nan")
        lr.append({"metric": m, "n_pairs": n, "icc_1_1": icc_1_1(a, b) if n else float("nan"),
                   "pearson_r": r, "mean_abs_diff": mad,
                   "mean_abs_diff_pct_of_mean": 100 * mad / float(np.mean(np.r_[a, b])) if n else float("nan"),
                   "between_subject_sd": float(np.std((a + b) / 2, ddof=1)) if n > 1 else float("nan")})
    lr = pd.DataFrame(lr)
    add("left_right", "n_subjects_with_two_scans", int(len(pairs) / 2) if len(pairs) else 0)
    add("left_right", "n_subjects_more_than_two_scans", int((counts > 2).sum()),
        "not used for L/R; check for duplicates")

    # ---- 3. blinded sample
    n_b = blinded_pack(out, use, n_blind) if len(use) else 0
    add("blinded_rating", "n_images", n_b, f"seed {BLIND_SEED}; see private blinded/ folder")

    # ---- write
    flag_cols = [c for c in df.columns if c.startswith("flag_")] + ["usable"]
    df[["scan_id", "subject", "eye"] + flag_cols].to_csv(out / "flags.csv", index=False)
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(reports_dir / "sanity_summary.csv", index=False)
    lr.to_csv(reports_dir / "lr_agreement.csv", index=False)
    with pd.option_context("display.width", 140, "display.max_colwidth", 60):
        print(summary.to_string(index=False))
        print("\nLeft vs right eye:")
        print(lr.round(3).to_string(index=False))
    print(f"\nwrote {reports_dir}/sanity_summary.csv and lr_agreement.csv (aggregates only)")
    print(f"per-scan flags and blinded images under {out} (private, do not commit)")
    return summary, lr


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", default="6mm_res_unet_seed0")
    ap.add_argument("--n-blind", type=int, default=15, help="scans in the blinded sample")
    ap.add_argument("--no-reference", action="store_true",
                    help="skip the OCTA-500 reference (needs the dataset and the model)")
    ap.add_argument("--exclude-csv", default=None,
                    help="de-identified table with subject and exclude columns; rows with "
                         "a non-empty exclude are dropped. Only those two columns are read.")
    ap.add_argument("--smoke", action="store_true", help="runs scripts/arias_segment.py --smoke")
    ap.add_argument("--task-id", type=int, default=None, help="unused (single job)")
    args = ap.parse_args()

    if args.smoke:
        sys.path.insert(0, str(REPO / "scripts"))
        import arias_segment
        arias_segment.smoke()
        return

    from paths import ARIAS_OUT_ROOT
    out = Path(ARIAS_OUT_ROOT) / args.tag
    cfg = json.loads((out / "config.json").read_text())
    exclude = ()
    if args.exclude_csv:
        t = pd.read_csv(args.exclude_csv, usecols=["subject", "exclude"], dtype=str,
                        keep_default_na=False)
        exclude = tuple(t.loc[t["exclude"].str.strip() != "", "subject"])
        print(f"excluding {len(exclude)} subjects marked in {args.exclude_csv}")
    reference = None
    if not args.no_reference:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        reference = octa500_reference(cfg["model_dir"], device)
    run(out, REPO / "reports" / "arias_lv" / args.tag, n_blind=args.n_blind,
        reference=reference, exclude_subjects=exclude)


if __name__ == "__main__":
    main()
