"""Why do a person's two eyes disagree? Left/right reliability diagnostics for ARIAS masks.

The first ARIAS sanity run found almost no left/right agreement (vessel fraction ICC 0.02
over 34 subjects) and a scan-level Spearman of -0.42 between vessel fraction and B-scan
quality. Before any group comparison, this script asks whether image quality explains
the disagreement. It never reads group labels, so it can guide pipeline choices without
biasing the later group test.

For each metric (vessel fraction, length density, caliber):
  icc_raw              ICC(1,1) over subjects with both eyes (as in arias_sanity.py)
  icc_quality_adjusted ICC(1,1) of residuals after a linear fit on B-scan quality
                       (fit across scans; the fit uses no group information)
  icc_good_pairs       ICC(1,1) using only pairs where BOTH eyes have quality at or
                       above the median scan quality
  rho_absdiff_vs_qdiff Spearman, across subjects, of |metric L - R| vs |quality L - R|
  rho_diff_vs_qdiff    Spearman of (R - L) metric vs (R - L) quality (signed)
  mean_r_minus_l, p_r_minus_l   systematic right-eye vs left-eye difference (paired t)
Also: ICC of the quality number itself, and how many distinct SNR values exist (the
first run's SNR correlations came out empty).

Outputs:
    reports/arias_lv/<tag>/reliability.csv   aggregates only (safe to commit)

Usage (from the repo root):
    python scripts/arias_reliability.py                       # default tag
    python scripts/arias_reliability.py --tag 6mm_res_unet_seed0
    python scripts/arias_reliability.py --smoke               # synthetic, laptop CPU
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np
import pandas as pd
from scipy import stats

from arias_sanity import icc_1_1

METRICS = ["vessel_fraction", "length_density_mm_inv", "mean_caliber_um"]
QUALITY = "bscan_quality_mean"


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       cwd=REPO, text=True).strip()
    except Exception:
        return "unknown"


def load(per_scan_csv):
    df = pd.read_csv(per_scan_csv, keep_default_na=False)
    df = df[df["error"] == ""].copy()
    for c in METRICS + [QUALITY, "snr", "snr_ang", "slab_empty_frac"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def pairs_wide(df, col):
    """Subjects with exactly one L and one R scan -> DataFrame with columns L, R."""
    two = df[df["eye"].isin(["L", "R"])]
    counts = two.groupby("subject")["eye"].nunique()
    keep = counts[counts == 2].index
    w = two[two["subject"].isin(keep)].pivot_table(index="subject", columns="eye",
                                                   values=col, aggfunc="first")
    return w.dropna()


def residualize(df, col, on=QUALITY):
    """Metric minus its least-squares line on quality (across all usable scans)."""
    ok = df[[col, on]].dropna()
    slope, intercept = np.polyfit(ok[on], ok[col], 1)
    return df[col] - (intercept + slope * df[on]), slope


def analyse(df):
    rows = []
    q_med = df[QUALITY].median()
    qw = pairs_wide(df, QUALITY)
    for m in METRICS:
        w = pairs_wide(df, m)
        q = qw.loc[w.index]
        df[m + "_resid"], slope = residualize(df, m)
        wr = pairs_wide(df, m + "_resid")
        good = q[(q["L"] >= q_med) & (q["R"] >= q_med)].index
        d, dq = w["R"] - w["L"], q["R"] - q["L"]
        t = stats.ttest_rel(w["R"], w["L"])
        rows.append({
            "metric": m, "n_pairs": len(w),
            "icc_raw": icc_1_1(w["L"], w["R"]),
            "icc_quality_adjusted": icc_1_1(wr["L"], wr["R"]),
            "quality_slope": slope,
            "n_good_pairs": len(good),
            "icc_good_pairs": icc_1_1(w.loc[good, "L"], w.loc[good, "R"]),
            "rho_absdiff_vs_qdiff": stats.spearmanr(d.abs(), dq.abs()).statistic,
            "rho_diff_vs_qdiff": stats.spearmanr(d, dq).statistic,
            "mean_r_minus_l": float(d.mean()), "p_r_minus_l": float(t.pvalue),
        })
    out = pd.DataFrame(rows)
    extra = {
        "icc_quality_between_eyes": icc_1_1(qw["L"], qw["R"]),
        "quality_median": float(q_med),
        "n_scans": len(df), "n_subjects": df["subject"].nunique(),
    }
    for c in ("snr", "snr_ang"):
        if c in df.columns:
            v = df[c].dropna()
            extra[f"{c}_n_found"] = len(v)
            extra[f"{c}_n_distinct"] = int(v.nunique())
    return out, extra


def run(per_scan_csv, out_csv):
    df = load(per_scan_csv)
    table, extra = analyse(df)
    for k, v in extra.items():
        table[k] = v
    table["git_commit"] = git_commit()
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_csv, index=False)
    with pd.option_context("display.width", 160):
        print(table.drop(columns=list(extra) + ["git_commit"]).round(3).to_string(index=False))
    print("\n" + "\n".join(f"{k}: {v}" for k, v in extra.items()))
    print(f"\nwrote {out_csv} (aggregates only)")
    return table


def smoke():
    """Synthetic cohort where quality drives most of the L/R gap: adjusted ICC must rise."""
    rng = np.random.default_rng(0)
    rows = []
    for s in range(40):
        person = rng.normal(0.09, 0.01)
        for eye in ("L", "R"):
            q = rng.normal(30, 3)
            vf = person - 0.004 * (q - 30) + rng.normal(0, 0.002)
            rows.append({"scan_id": f"101-{1000 + s}_{eye}", "subject": f"101-{1000 + s}",
                         "eye": eye, "error": "", "vessel_fraction": vf,
                         "length_density_mm_inv": vf * 25, "mean_caliber_um": 40 + vf,
                         QUALITY: q, "snr": 7.0, "snr_ang": "", "slab_empty_frac": 0.0})
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "per_scan.csv"
        pd.DataFrame(rows).to_csv(p, index=False)
        t = run(p, Path(tmp) / "reliability.csv")
    r = t.set_index("metric").loc["vessel_fraction"]
    assert r["icc_quality_adjusted"] > r["icc_raw"] + 0.2, r
    assert r["snr_n_distinct"] == 1
    print("SMOKE OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", default="6mm_res_unet_seed0")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--task-id", type=int, default=None, help="unused (single job)")
    args = ap.parse_args()
    if args.smoke:
        smoke()
        return
    from paths import ARIAS_OUT_ROOT
    run(Path(ARIAS_OUT_ROOT) / args.tag / "per_scan.csv",
        REPO / "reports" / "arias_lv" / args.tag / "reliability.csv")


if __name__ == "__main__":
    main()
