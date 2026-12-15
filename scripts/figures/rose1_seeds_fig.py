"""Figures for the seeded ROSE-1 ablation (rose1_seeds) from committed CSVs.

Runs on the laptop (no Oscar needed). Reads only reports/rose1_seeds/.

One "run" = one fold model of one seed (5 folds x 3 seeds = 15 runs per variant).
Per-image score used for the paired tests = mean over those 15 runs (the same unit as
stats-compare, so the means and Holm p-values in stats_dice_*.csv match what is drawn).
The ci95 columns in those CSVs are bootstrap CIs, which undercover at n = 9, so this
script computes t-based CIs itself and writes them to reports/rose1_seeds/ci_t.csv.

Outputs (reports/figures/, SVG + 300 dpi PNG):
    rose1_seeds_paired    paired Dice difference vs plain U-Net, per image, with t-based
                          95% CI and Holm p from the stats CSVs. Panel A raw (R1/R2,
                          pre-specified), panel B preprocessed (exploratory).
    rose1_seeds_spread    Dice of every run, colored by seed; shows seed vs fold spread.
    rose1_seeds_tradeoff  sensitivity vs precision per variant (raw); residual variants
                          gain precision and lose sensitivity.
Also writes reports/rose1_seeds/ci_t.csv (t-based 95% CIs, Dice and AP, both conditions).

Usage (from the repo root):
    python scripts/figures/rose1_seeds_fig.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sps

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "reports" / "rose1_seeds"
OUT = REPO / "reports" / "figures"
BLUE, ORANGE, GREY = "#0072B2", "#E69F00", "#7F7F7F"

VARIANTS = ["res_unet", "att_res_unet", "attention_unet", "se_unet"]  # compared to unet
ORDER = ["unet"] + VARIANTS
LABELS = {"unet": "U-Net", "res_unet": "Res", "att_res_unet": "Att+Res",
          "attention_unet": "Att", "se_unet": "SE"}
DS_TITLE = {"rose1_raw": "Raw images", "rose1_prep": "Preprocessed (CLAHE + median)"}


def set_paper_style():
    matplotlib.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "svg.fonttype": "none", "savefig.bbox": "tight", "savefig.dpi": 300,
    })


def save(fig, stem):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "png"):
        fig.savefig(OUT / f"{stem}.{ext}")
    plt.close(fig)
    print(f"wrote {OUT / stem}.svg and .png")


def load_runs():
    """Per-image rows for single fold models only (the 'ens' rows are fold ensembles)."""
    df = pd.read_csv(SRC / "per_image.csv", keep_default_na=False, dtype=str)
    df = df[df["fold"] != "ens"].copy()
    for c in ("dice", "sensitivity", "precision", "ap"):
        df[c] = df[c].astype(float)
    return df


CI_ROWS = []  # (dataset, variant, mean, low, high), printed so slide text can be checked


def fmt_p(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def paired_figure(df):
    """x = variant, y = Dice(variant) - Dice(unet) per image. Grey dots = images,
    diamond = mean, bar = t-based 95% CI (computed here), p = Holm from the stats CSV."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    per_img = df.groupby(["dataset", "model", "image_id"])["dice"].mean()
    for ax, ds in zip(axes, ["rose1_raw", "rose1_prep"]):
        stats = pd.read_csv(SRC / f"stats_dice_{ds}.csv", keep_default_na=False)
        stats = stats.set_index("variant")
        base = per_img.loc[(ds, "unet")]
        ax.axhline(0, color=GREY, lw=0.8, ls="--", zorder=0)
        rng = np.random.default_rng(0)
        for i, v in enumerate(VARIANTS):
            diff = per_img.loc[(ds, v)] - base           # aligned on image_id
            x = i + rng.uniform(-0.12, 0.12, len(diff))
            ax.scatter(x, diff.values, s=10, color=GREY, alpha=0.6, lw=0, zorder=1)
            s = stats.loc[v]
            # The CSV's ci95 columns are bootstrap CIs, which undercover at n = 9, so we
            # draw the t-based CI instead (mean +/- t(0.975, n-1) * SD / sqrt(n)).
            n = len(diff)
            half = sps.t.ppf(0.975, n - 1) * diff.std(ddof=1) / np.sqrt(n)
            CI_ROWS.append((ds, v, diff.mean(), diff.mean() - half, diff.mean() + half))
            # Blue marks the primary comparison R1, which exists only in the raw panel.
            color = BLUE if (v == "res_unet" and ds == "rose1_raw") else ORANGE
            ax.errorbar(i + 0.28, diff.mean(), yerr=half,
                        fmt="D", ms=5, color=color, capsize=3, lw=1.3, zorder=2)
            ax.text(i, 0.0215, f"{fmt_p(s['p_ttest_holm'])}\n{int(s['images_improved'])}/9 up",
                    ha="center", va="top", fontsize=7)
        ax.set_xticks(range(len(VARIANTS)))
        ax.set_xticklabels([LABELS[v] for v in VARIANTS])
        ax.set_xlim(-0.5, len(VARIANTS) - 0.4)
        ax.set_ylim(-0.022, 0.022)
        tag = "pre-specified (R1, R2)" if ds == "rose1_raw" else "exploratory"
        ax.set_title(f"{DS_TITLE[ds]}, {tag}", fontsize=9)
    axes[0].set_ylabel("Dice difference vs U-Net")
    fig.tight_layout()
    save(fig, "rose1_seeds_paired")


def write_t_cis(df):
    """t-based 95% CI of the per-image paired difference vs unet, for slides/tables."""
    rows = []
    for metric in ("dice", "ap"):
        per_img = df.groupby(["dataset", "model", "image_id"])[metric].mean()
        for ds in ("rose1_raw", "rose1_prep"):
            base = per_img.loc[(ds, "unet")]
            for v in VARIANTS:
                diff = per_img.loc[(ds, v)] - base
                n = len(diff)
                half = sps.t.ppf(0.975, n - 1) * diff.std(ddof=1) / np.sqrt(n)
                rows.append({"metric": metric, "dataset": ds, "baseline": "unet",
                             "variant": v, "n_images": n, "mean_diff": diff.mean(),
                             "ci95_t_low": diff.mean() - half,
                             "ci95_t_high": diff.mean() + half,
                             "images_improved": int((diff > 0).sum())})
    out = SRC / "ci_t.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out}")


def spread_figure(df):
    """Every run's test Dice (mean over 9 images), one color per seed."""
    run = df.groupby(["dataset", "model", "seed", "fold"])["dice"].mean().reset_index()
    seed_colors = {"0": BLUE, "1": ORANGE, "2": GREY}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for ax, ds in zip(axes, ["rose1_raw", "rose1_prep"]):
        r = run[run["dataset"] == ds]
        for i, m in enumerate(ORDER):
            g = r[r["model"] == m]
            for j, (sd, gs) in enumerate(g.groupby("seed")):
                x = i + (j - 1) * 0.18 + np.linspace(-0.05, 0.05, len(gs))
                ax.scatter(x, gs["dice"], s=10, color=seed_colors[sd], lw=0,
                           label=f"seed {sd}" if i == 0 else None)
            ax.errorbar(i + 0.38, g["dice"].mean(), yerr=g["dice"].std(ddof=1),
                        fmt="_", ms=8, color="black", capsize=2, lw=1)
        ax.set_xticks(range(len(ORDER)))
        ax.set_xticklabels([LABELS[m] for m in ORDER])
        ax.set_title(DS_TITLE[ds], fontsize=9)
    axes[0].set_ylabel("Test Dice per run (9 images)")
    axes[0].legend(frameon=False, loc="lower left", ncol=3, handletextpad=0.1,
                   columnspacing=0.6)
    fig.tight_layout()
    save(fig, "rose1_seeds_spread")


def tradeoff_figure(df):
    """Sensitivity vs precision on raw images: faint points = runs, big = mean of 15."""
    r = df[df["dataset"] == "rose1_raw"]
    run = r.groupby(["model", "seed", "fold"])[["sensitivity", "precision"]].mean()
    run = run.reset_index()
    colors = {"unet": BLUE, "res_unet": ORANGE, "att_res_unet": ORANGE,
              "attention_unet": GREY, "se_unet": GREY}
    markers = {"unet": "o", "res_unet": "s", "att_res_unet": "D",
               "attention_unet": "^", "se_unet": "v"}
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    for m in ORDER:
        g = run[run["model"] == m]
        ax.scatter(g["sensitivity"], g["precision"], s=8, color=colors[m], alpha=0.25,
                   marker=markers[m], lw=0)
        ax.scatter(g["sensitivity"].mean(), g["precision"].mean(), s=45, color=colors[m],
                   marker=markers[m], edgecolor="black", lw=0.6, label=LABELS[m], zorder=3)
    ax.set_xlabel("Sensitivity")
    ax.set_ylabel("Precision")
    ax.set_title("Raw images, 15 runs per variant", fontsize=9)
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout()
    save(fig, "rose1_seeds_tradeoff")


CAPTIONS = """Caption drafts:
rose1_seeds_paired: Per-image Dice difference from plain U-Net on the 9 ROSE-1 test
images. Grey points = images (each the mean of 15 models: 5 folds x 3 seeds). Diamonds =
mean difference (blue = primary comparison R1, panel A only), bars = t-based 95% CI
(unadjusted; values in reports/rose1_seeds/ci_t.csv). p = paired t-test over images,
Holm-corrected over 4 variants. The raw comparisons were specified after an exploratory run on the same
test images, so they are not an independent confirmation. Preprocessed panel is exploratory.
rose1_seeds_spread: Test Dice of each trained model (mean over 9 images), colored by seed;
black bars = mean and SD over all 15 runs. Seed-to-seed spread is small next to fold-to-fold
spread. SDs describe training variability on a fixed test set, not test-image sampling.
rose1_seeds_tradeoff: Mean sensitivity and precision per variant on raw images (large
markers, mean of 15 runs; small markers = individual runs), threshold 0.5. Residual
variants trade sensitivity for precision."""


def main():
    set_paper_style()
    df = load_runs()
    paired_figure(df)
    write_t_cis(df)
    for ds, v, m, lo, hi in CI_ROWS:
        print(f"{ds:10s} {v:15s} diff {m:+.4f}  t-CI {lo:+.4f} to {hi:+.4f}")
    spread_figure(df)
    tradeoff_figure(df)
    print(CAPTIONS)


if __name__ == "__main__":
    main()
