"""Figures that show what the three ARIAS vessel measures mean.

The measures come from a binary vessel mask (src/arias.py, vessel_metrics):
    vessel fraction   vessel pixels / all pixels
    length density    skeleton length (mm) / field area (mm^2)
    mean caliber      vessel area / skeleton length, a rough average width (um)

Three modes:

  --synthetic (default, laptop, no data needed)
      Draws vessels of KNOWN width (30, 45, 75 um) at 15 um/px, measures them with
      arias.vessel_metrics, and shows mask, skeleton and local width side by side.
      Doubles as a check that the caliber estimate is in the right range.
      -> reports/figures/vessel_measures_synthetic.{svg,png}

  --octa500 [IDS ...] (Oscar: needs OCTA-500 and the 6 mm checkpoints)
      Public OCTA-500 6 mm test images: input, ground truth vs prediction
      (TP white, missed orange, extra blue), skeleton, local width, with the three
      measures for the label and for the prediction. Default IDs: 10197 (median
      Dice of the deployed model, 0.896) and 10043 (lowest Dice, 0.711), chosen
      from reports/octa500_6mm_lv/per_image.csv. Public data, so the output is
      committed. -> reports/figures/octa500_6mm_examples.{svg,png}

  --arias TAG (Oscar: reads private/arias_out/TAG/ from scripts/arias_segment.py)
      PRIVATE OUTPUT ONLY. Renders (a) the scan with the median vessel fraction and
      (b) the both-eye subject with the largest left/right vessel-fraction gap,
      one column per scan (input image above, mask overlay below). Panels are labelled "Example scan",
      "Left eye", "Right eye" with measures and B-scan quality only: no subject
      code, scan id or group label appears in the image or in the printout.
      Also a left vs right eye vessel-fraction scatter (unlabeled points).
      Writes to private/arias_figs/ (gitignored). Whether ARIAS images go into a
      lab-meeting deck is James's and the PI's call; never commit them.

Usage (from the repo root):
    python scripts/figures/vessel_measures_fig.py                 # synthetic
    python scripts/figures/vessel_measures_fig.py --octa500       # Oscar
    python scripts/figures/vessel_measures_fig.py --arias 6mm_res_unet_seed0   # Oscar
"""

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.morphology import skeletonize

import arias

BLUE, ORANGE, GREY = "#0072B2", "#E69F00", "#7F7F7F"
UM = arias.TARGET_UM_PER_PX            # 15 um/px, the scale every mask here is at
DEFAULT_OCTA_IDS = ["10197", "10043"]
DEFAULT_MODEL_DIR = "results/octa500_6mm_lv/dataset-octa500_6mm_lv__model-res_unet__seed-0"


def set_paper_style():
    matplotlib.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "svg.fonttype": "none", "savefig.bbox": "tight", "savefig.dpi": 300,
    })


def save(fig, out_dir, stem):
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "png"):
        fig.savefig(out_dir / f"{stem}.{ext}")
    plt.close(fig)
    print(f"wrote {out_dir / stem}.svg and .png")


# ------------------------------------------------------------------ drawing helpers
def hex_rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float) / 255


def local_width_um(mask):
    """Width at each skeleton pixel = 2 x distance to the nearest background pixel.
    For display only: the reported caliber is area / length (arias.vessel_metrics)."""
    m = mask.astype(np.uint8)
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    skel = skeletonize(m.astype(bool))
    width = np.full(m.shape, np.nan)
    width[skel] = 2 * dist[skel] * UM
    return skel, width


def thick(skel, px=1):
    """Dilate a 1-px skeleton so it stays visible after downsampling to a slide."""
    k = np.ones((2 * px + 1, 2 * px + 1), np.uint8)
    return cv2.dilate(skel.astype(np.uint8), k) > 0


def mask_panel(ax, img, mask, title):
    """Grey image (or dark background) with the mask in orange."""
    base = np.zeros(mask.shape + (3,)) + 0.12 if img is None else \
        np.repeat((img / 255.0)[..., None], 3, axis=2) * 0.8
    rgb = base.copy()
    # Solid orange on a blank background; blended over a real image so it shows through.
    rgb[mask] = hex_rgb(ORANGE) if img is None else 0.35 * base[mask] + 0.65 * hex_rgb(ORANGE)
    ax.imshow(rgb)
    ax.set_title(title)


def skeleton_panel(ax, mask, skel, title):
    rgb = np.zeros(mask.shape + (3,)) + 0.12
    rgb[mask] = 0.30
    rgb[thick(skel)] = hex_rgb(BLUE) * 0.6 + 0.4  # light blue so it reads on dark grey
    ax.imshow(rgb)
    ax.set_title(title)


def width_panel(ax, mask, width, title, vmax=90):
    rgb = np.zeros(mask.shape + (3,)) + 0.12
    rgb[mask] = 0.30
    ax.imshow(rgb)
    w = width.copy()
    w_thick = np.full(w.shape, np.nan)
    # spread each skeleton value to its dilated neighbourhood for visibility
    vals = np.nan_to_num(w, nan=0).astype(np.float32)
    grown = cv2.dilate(vals, np.ones((3, 3), np.uint8))
    sel = thick(~np.isnan(w))
    w_thick[sel] = grown[sel]
    im = ax.imshow(w_thick, cmap="cividis", vmin=0, vmax=vmax, interpolation="nearest")
    ax.set_title(title)
    return im


def tp_fn_fp_panel(ax, gt, pred, title):
    """TP white, FN (missed) orange, FP (extra) blue on a dark background."""
    rgb = np.zeros(gt.shape + (3,)) + 0.08
    rgb[gt & pred] = 0.95
    rgb[gt & ~pred] = hex_rgb(ORANGE)
    rgb[~gt & pred] = hex_rgb(BLUE)
    ax.imshow(rgb)
    ax.set_title(title)


def fmt(m, sep="   "):
    return (f"VF {100 * m['vessel_fraction']:.1f}%{sep}"
            f"LD {m['length_density_mm_inv']:.2f} mm/mm²{sep}"
            f"cal {m['mean_caliber_um']:.0f} µm")


def clean(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


# ------------------------------------------------------------------ synthetic
def segment_distance(shape, a, b):
    """Distance (px) from every pixel centre to the line segment a-b (x, y order)."""
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(float)
    (ax_, ay), (bx, by) = a, b
    dx, dy = bx - ax_, by - ay
    t = np.clip(((xx - ax_) * dx + (yy - ay) * dy) / (dx * dx + dy * dy), 0, 1)
    return np.hypot(xx - (ax_ + t * dx), yy - (ay + t * dy))


# (segments, width in um). Widths are exact: a pixel is vessel when its centre lies
# within width/2 of the centre line. (cv2.line's thickness adds about 2 px, so it is
# not used here.)
TREE = [
    ([((40, 200), (200, 200))], 75),
    ([((200, 200), (330, 90)), ((200, 200), (330, 310))], 45),
    ([((270, 140), (360, 170)), ((290, 120), (300, 40)), ((265, 255), (250, 370)),
      ((300, 290), (370, 250)), ((120, 200), (90, 80)), ((140, 200), (170, 340))], 30),
]


def synthetic_mask(size=400):
    """A small branching tree with vessels 75, 45 and 30 um wide (5, 3, 2 px)."""
    m = np.zeros((size, size), bool)
    for segs, w_um in TREE:
        for a, b in segs:
            m |= segment_distance(m.shape, a, b) <= (w_um / UM) / 2
    return m


def drawn_caliber_um():
    """Length-weighted mean of the drawn widths: what a perfect estimate would give
    if branches did not overlap."""
    num = den = 0.0
    for segs, w_um in TREE:
        for a, b in segs:
            L = np.hypot(b[0] - a[0], b[1] - a[1])
            num += L * w_um
            den += L
    return num / den


def run_synthetic(out_dir):
    mask = synthetic_mask()
    met = arias.vessel_metrics(mask, um_per_px=UM)
    skel, width = local_width_um(mask)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9))
    mask_panel(axes[0], None, mask,
               f"Vessel fraction\nvessel px / all px\n= {100 * met['vessel_fraction']:.1f}%")
    skeleton_panel(axes[1], mask, skel,
                   f"Length density\nskeleton length / area\n= "
                   f"{met['length_density_mm_inv']:.2f} mm/mm²")
    im = width_panel(axes[2], mask, width,
                     f"Mean caliber\nvessel area / length\n= {met['mean_caliber_um']:.0f} µm")
    for ax in axes:
        clean(ax)
    cb = fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.03)
    cb.set_label("local width (µm)", fontsize=7)
    cb.ax.tick_params(labelsize=7)
    fig.text(0.5, -0.04, "Synthetic vessels drawn 75, 45 and 30 µm wide at 15 µm/px (6 mm "
             f"field, 400 px). Length-weighted drawn width {drawn_caliber_um():.0f} µm, "
             f"measured {met['mean_caliber_um']:.0f} µm.\nLocal width (2 x distance to "
             "the vessel edge) is shown for illustration; the reported caliber is area / length.",
             ha="center", fontsize=7, color=GREY)
    fig.tight_layout()
    save(fig, out_dir, "vessel_measures_synthetic")
    print({k: round(v, 4) for k, v in met.items()})
    print(f"drawn (length-weighted) mean width: {drawn_caliber_um():.1f} um; "
          f"measured area/length: {met['mean_caliber_um']:.1f} um")


# ------------------------------------------------------------------ OCTA-500 (Oscar)
def run_octa500(ids, model_dir, out_dir, device):
    from dataset import get_split
    _, _, test_imgs, test_masks = get_split("octa500_6mm_lv")
    by_id = {Path(p).stem: (p, q) for p, q in zip(test_imgs, test_masks)}
    missing = [i for i in ids if i not in by_id]
    if missing:
        sys.exit(f"not in the 6 mm test set: {missing}")
    models, names = arias.load_fold_models(model_dir, device)
    print(f"model: {len(models)} folds from {model_dir}")
    fig, axes = plt.subplots(len(ids), 4, figsize=(7.2, 2.4 * len(ids) + 0.4), squeeze=False)
    for row, i in zip(axes, ids):
        ip, mp = by_id[i]
        img = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
        gt = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) > 127
        pred = arias.predict_ensemble(models, img, device=device) > arias.THRESHOLD
        dice = 2 * (gt & pred).sum() / (gt.sum() + pred.sum())
        mg, mp_ = arias.vessel_metrics(gt, UM), arias.vessel_metrics(pred, UM)
        skel, width = local_width_um(pred)
        row[0].imshow(img, cmap="gray")
        row[0].set_title(f"OCTA-500 {i} (input)")
        tp_fn_fp_panel(row[1], gt, pred, f"Label vs model, Dice {dice:.3f}")
        skeleton_panel(row[2], pred, skel, "Model skeleton")
        width_panel(row[3], pred, width, "Model local width")
        for ax in row:
            clean(ax)
        # Measures as axis labels, so tight_layout leaves room without widening columns.
        row[2].set_xlabel("Label: " + fmt(mg, "\n"), fontsize=6.5)
        row[3].set_xlabel("Model: " + fmt(mp_, "\n"), fontsize=6.5)
        print(f"{i}: dice {dice:.4f} | label {fmt(mg)} | model {fmt(mp_)}")
    fig.text(0.5, -0.01, "White = both, orange = missed by model, blue = extra in model. "
             "Model = 6 mm res_unet seed-0 fold ensemble, threshold 0.5.",
             ha="center", fontsize=7, color=GREY)
    fig.tight_layout()
    save(fig, out_dir, "octa500_6mm_examples")


# ------------------------------------------------------------------ ARIAS (Oscar, private)
def run_arias(tag, out_dir):
    import pandas as pd
    src = REPO / "private" / "arias_out" / tag
    df = pd.read_csv(src / "per_scan.csv", keep_default_na=False)
    df = df[df["error"] == ""].copy()
    for c in ("vessel_fraction", "bscan_quality_mean"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # (a) scan with the median vessel fraction
    med = df.iloc[(df["vessel_fraction"] - df["vessel_fraction"].median()).abs().argsort()[:1]]
    # (b) subject with both eyes and the largest left/right gap
    two = df[df["eye"].isin(["L", "R"])]
    w = two.pivot_table(index="subject", columns="eye", values="vessel_fraction", aggfunc="first")
    w = w.dropna()
    gap_subject = (w["L"] - w["R"]).abs().idxmax()
    pair = two[two["subject"] == gap_subject].sort_values("eye")
    panels = [("Typical scan, median vessel fraction", med.iloc[0])] + \
             [(("Left eye" if r["eye"] == "L" else "Right eye") + ", largest L/R gap", r)
              for _, r in pair.iterrows()]
    # Landscape for a slide: one column per scan, rows = input image, then mask overlay.
    fig, axes = plt.subplots(2, len(panels), figsize=(2.3 * len(panels), 5.2), squeeze=False)
    for j, (label, r) in enumerate(panels):
        img = cv2.imread(str(src / "input15" / f"{r['scan_id']}.png"), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(src / "mask" / f"{r['scan_id']}.png"), cv2.IMREAD_GRAYSCALE) > 127
        m = arias.vessel_metrics(mask, UM)
        top, bottom = axes[0][j], axes[1][j]
        top.imshow(img, cmap="gray")
        top.set_title(label.replace(", ", "\n"), fontsize=8)
        mask_panel(bottom, img, mask, "")
        for ax in (top, bottom):
            clean(ax)
        bottom.set_xlabel(fmt(m, "\n") + f"\nB-scan quality {r['bscan_quality_mean']:.1f}",
                          fontsize=7)
    axes[1][0].set_ylabel("Mask (orange)", fontsize=8)
    fig.text(0.5, -0.03, "ARIAS (Heidelberg), 15 µm/px, 6 mm OCTA-500 model. Pilot; "
             "masks not yet visually validated.", ha="center", fontsize=7, color=GREY)
    fig.tight_layout()
    save(fig, out_dir, f"arias_examples_{tag}")
    print("Rendered 3 panels (no ids printed). Keep this file under private/.")

    # Left vs right vessel fraction, one unlabeled point per subject with both eyes.
    fig, ax = plt.subplots(figsize=(3.0, 3.0))
    x, y = 100 * w["L"], 100 * w["R"]
    lo, hi = min(x.min(), y.min()) - 0.3, max(x.max(), y.max()) + 0.3
    ax.plot([lo, hi], [lo, hi], color=GREY, lw=0.8, ls="--")
    ax.scatter(x, y, s=14, color=BLUE, lw=0)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("Left eye vessel fraction (%)")
    ax.set_ylabel("Right eye vessel fraction (%)")
    ax.set_title(f"{len(w)} subjects with both eyes", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, out_dir, f"arias_left_right_{tag}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--synthetic", action="store_true", help="default mode")
    g.add_argument("--octa500", nargs="*", metavar="ID", help="6 mm test IDs (Oscar)")
    g.add_argument("--arias", metavar="TAG", help="private/arias_out/TAG (Oscar, private)")
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--device", default="cuda" if _has_cuda() else "cpu")
    a = ap.parse_args()
    set_paper_style()
    if a.octa500 is not None:
        run_octa500(a.octa500 or DEFAULT_OCTA_IDS, REPO / a.model_dir,
                    REPO / "reports" / "figures", a.device)
    elif a.arias:
        run_arias(a.arias, REPO / "private" / "arias_figs")
    else:
        run_synthetic(REPO / "reports" / "figures")


def _has_cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


if __name__ == "__main__":
    main()
