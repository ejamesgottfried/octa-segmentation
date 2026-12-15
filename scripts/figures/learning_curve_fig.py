"""Learning-curve figure and table from reports/learning_curve/per_image.csv.

Runs on the laptop (no Oscar needed) once the per-image CSV is committed.

One "run" = one trained model (one training size, one repeat). Its score = mean over
the test images. For each training size we report the mean and SD across repeats,
and the gain over the next smaller size. Because sizes within a repeat share the seed
and are nested, the gain is computed PER REPEAT (paired) and then averaged.

Outputs:
    reports/learning_curve/curve_summary.csv
    reports/figures/learning_curve.svg and .png (one panel per dataset)

Usage (from the repo root):
    python scripts/figures/learning_curve_fig.py
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
BLUE, ORANGE, GREY = "#0072B2", "#E69F00", "#7F7F7F"
METRICS = {"dice": ("Dice", BLUE), "ap": ("AP (AUPRC)", ORANGE)}
TITLES = {
    "octa500_6mm_lv": "OCTA-500 6 mm, large vessels (manual GT)",
    "rose1_raw": "ROSE-1 SVC (manual GT)",
}


def set_paper_style():
    matplotlib.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "svg.fonttype": "none", "savefig.bbox": "tight", "savefig.dpi": 300,
    })


def run_scores(per_image):
    """One row per trained model: test-set mean of each metric."""
    df = per_image[per_image["fold"].astype(str) != "ens"].copy()  # 1 model, so ens = fold 1
    for m in METRICS:
        df[m] = pd.to_numeric(df[m], errors="coerce")
    df["n_train"] = df["n_train"].astype(int)
    df["repeat"] = df["repeat"].astype(int)
    return df.groupby(["dataset", "n_train", "repeat"])[list(METRICS)].mean().reset_index()


def summarize(runs):
    """Per dataset and size: mean, SD (across repeats), n repeats, and paired gain
    over the next smaller size (mean and SD of the per-repeat differences)."""
    rows = []
    for ds, g in runs.groupby("dataset"):
        sizes = sorted(g["n_train"].unique())
        wide = {m: g.pivot(index="repeat", columns="n_train", values=m) for m in METRICS}
        for i, n in enumerate(sizes):
            row = {"dataset": ds, "n_train": n,
                   "frac_of_pool": round(n / max(sizes), 3),
                   "n_repeats": int(wide["dice"][n].notna().sum())}
            for m in METRICS:
                row[f"{m}_mean"] = wide[m][n].mean()
                row[f"{m}_sd"] = wide[m][n].std(ddof=1)
                if i > 0:
                    diff = (wide[m][n] - wide[m][sizes[i - 1]]).dropna()
                    row[f"{m}_gain_vs_prev_mean"] = diff.mean()
                    row[f"{m}_gain_vs_prev_sd"] = diff.std(ddof=1)
                else:
                    row[f"{m}_gain_vs_prev_mean"] = row[f"{m}_gain_vs_prev_sd"] = np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def make_figure(per_image, out_dir, summary_path=None):
    """per_image: DataFrame or CSV path. Writes learning_curve.svg/.png into out_dir."""
    if not isinstance(per_image, pd.DataFrame):
        per_image = pd.read_csv(per_image, keep_default_na=False, dtype={"fold": str})
    set_paper_style()
    runs = run_scores(per_image)
    summary = summarize(runs)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if summary_path is not None:
        summary.to_csv(summary_path, index=False)
        print(f"wrote {summary_path}")

    datasets = [d for d in TITLES if d in set(runs["dataset"])] + \
               sorted(set(runs["dataset"]) - set(TITLES))
    fig, axes = plt.subplots(1, len(datasets), figsize=(3.6 * len(datasets), 3.0),
                             squeeze=False)
    rng = np.random.default_rng(0)  # small horizontal jitter so points do not overlap
    for ax, ds in zip(axes[0], datasets):
        r = runs[runs["dataset"] == ds]
        s = summary[summary["dataset"] == ds]
        for m, (label, color) in METRICS.items():
            jitter = np.exp(rng.uniform(-0.04, 0.04, len(r)))  # multiplicative: log x-axis
            ax.scatter(r["n_train"] * jitter, r[m], s=8, color=color, alpha=0.35, lw=0)
            ax.errorbar(s["n_train"], s[f"{m}_mean"], yerr=s[f"{m}_sd"], color=color,
                        marker="o", ms=4, capsize=2, lw=1.2, label=label)
        ax.set_xscale("log")
        ax.set_xticks(s["n_train"])
        ax.set_xticklabels([str(n) for n in s["n_train"]])
        ax.minorticks_off()
        ax.set_xlabel("Training images")
        ax.set_ylabel("Test score")
        ax.set_title(TITLES.get(ds, ds), fontsize=9)
        n_rep = int(s["n_repeats"].max())
        ax.text(0.98, 0.03, f"{n_rep} repeats per size", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=7, color=GREY)
    axes[0][0].legend(loc="center left", frameon=False)  # empty band between the two lines
    fig.tight_layout()
    for ext in ("svg", "png"):
        fig.savefig(out_dir / f"learning_curve.{ext}")
    plt.close(fig)
    print(f"wrote {out_dir / 'learning_curve.svg'} and .png")
    return summary


CAPTION = ("Caption draft: Test score vs number of training images (log scale). "
           "Points = individual models (one per subset and seed); line = mean, "
           "error bars = SD across repeats. Subsets are nested within a repeat; the "
           "validation and test sets are fixed. Panels use different test sets, so "
           "absolute values are not comparable between panels.")


def main():
    src = REPO / "reports" / "learning_curve" / "per_image.csv"
    if not src.exists():
        sys.exit(f"{src} not found. Run scripts/evaluate_experiment.py learning_curve on "
                 "Oscar and commit reports/learning_curve/ first.")
    make_figure(src, REPO / "reports" / "figures",
                summary_path=REPO / "reports" / "learning_curve" / "curve_summary.csv")
    print(CAPTION)


if __name__ == "__main__":
    main()
