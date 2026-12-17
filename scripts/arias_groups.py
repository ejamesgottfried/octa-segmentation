"""EXPLORATORY ARIAS group comparison (LR / HR / MCI) of vessel measurements. Pilot only.

Pre-registered as R4 (primary) and R5 (secondary) in docs/RESULTS.md on 2026-12-16,
before group labels were joined to any mask output. Read the caveat first: the left/right
eye check FAILED (ICC 0.02, E8b), so these numbers are a feasibility demo, not evidence.
A null result is expected even if a true difference exists.

Design (one row per SUBJECT, so a person's two eyes are not counted as two people):
  feature   = mean over that subject's usable eyes (vessel fraction, length density, caliber)
  quality   = mean B-scan quality over the same eyes
  model     = OLS: feature ~ group (LR reference) + age + sex + quality
  report    = adjusted MCI - LR and HR - LR differences with 95% CI and p, plus raw group
              mean and 95% CI per group, plus the age slope (vessel density is known to
              fall with age, so a missing age effect is another sign of measurement noise)

Inputs (both stay private, never committed):
  private/arias_out/<tag>/per_scan.csv   from scripts/arias_segment.py
  private/arias_subjects_deid.csv        from scripts/deidentify_arias.py (subject, group,
                                         sex, age, exclude); rows with exclude set are dropped
Outputs (aggregates only, safe to commit):
  reports/arias_lv/<tag>/groups_means.csv      n, mean, SD, 95% CI per group and feature
  reports/arias_lv/<tag>/groups_model.csv      adjusted differences, age slope, model n
  reports/arias_lv/<tag>/groups_vessel_fraction.{png,svg}   means with 95% CI only

Usage (from the repo root):
    python scripts/arias_groups.py
    python scripts/arias_groups.py --tag 6mm_res_unet_seed0 --subjects private/arias_subjects_deid.csv
    python scripts/arias_groups.py --smoke          # synthetic, laptop CPU
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

import numpy as np
import pandas as pd
from scipy import stats

FEATURES = ["vessel_fraction", "length_density_mm_inv", "mean_caliber_um"]
QUALITY = "bscan_quality_mean"
GROUPS = ["LR", "HR", "MCI"]          # LR is the reference level
BLUE, ORANGE = "#0072B2", "#E69F00"


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       cwd=REPO, text=True).strip()
    except Exception:
        return "unknown"


def subject_table(per_scan_csv, subjects_csv):
    """One row per subject: eye-averaged features and quality, joined to group/age/sex."""
    scans = pd.read_csv(per_scan_csv, keep_default_na=False)
    scans = scans[scans["error"] == ""].copy()
    for c in FEATURES + [QUALITY]:
        scans[c] = pd.to_numeric(scans[c], errors="coerce")
    per_subj = scans.groupby("subject").agg(
        **{c: (c, "mean") for c in FEATURES + [QUALITY]}, n_eyes=("scan_id", "count"))

    subj = pd.read_csv(subjects_csv, dtype=str, keep_default_na=False)
    subj = subj[["subject", "group", "sex", "age"] +
                (["exclude"] if "exclude" in subj.columns else [])]
    if "exclude" in subj.columns:
        subj = subj[subj["exclude"].str.strip() == ""]
    subj["group"] = subj["group"].str.strip().str.upper()
    subj["sex"] = subj["sex"].str.strip().str.upper().str[:1]
    subj["age"] = pd.to_numeric(subj["age"], errors="coerce")
    t = per_subj.join(subj.set_index("subject"), how="inner")
    t = t[t["group"].isin(GROUPS)]
    return t, {"n_subjects_with_masks": len(per_subj), "n_joined": len(t)}


def ols(y, X):
    """Ordinary least squares. Returns coefficients, standard errors, residual df."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    df = len(y) - X.shape[1]
    sigma2 = resid @ resid / df
    se = np.sqrt(np.diag(sigma2 * np.linalg.inv(X.T @ X)))
    return beta, se, df


def design(t):
    """Columns: intercept, HR, MCI (vs LR), age, male (vs female), quality.
    Age and quality are centred so the intercept is an adjusted LR mean."""
    X = pd.DataFrame({"intercept": 1.0}, index=t.index)
    for g in GROUPS[1:]:
        X[f"group_{g}"] = (t["group"] == g).astype(float)
    X["age_per_year"] = t["age"] - t["age"].mean()
    X["male"] = (t["sex"] == "M").astype(float)
    X["quality"] = t[QUALITY] - t[QUALITY].mean()
    return X


def analyse(t):
    means, model = [], []
    for f in FEATURES:
        for g in GROUPS:
            v = t.loc[t["group"] == g, f].dropna()
            n = len(v)
            sem = v.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
            half = stats.t.ppf(0.975, n - 1) * sem if n > 1 else np.nan
            means.append({"feature": f, "group": g, "n_subjects": n, "mean": v.mean(),
                          "sd": v.std(ddof=1), "ci95_low": v.mean() - half,
                          "ci95_high": v.mean() + half})
        d = t.dropna(subset=[f, "age", QUALITY])
        d = d[d["sex"].isin(["M", "F"])]
        X = design(d)
        beta, se, df = ols(d[f].to_numpy(float), X.to_numpy(float))
        tcrit = stats.t.ppf(0.975, df)
        sd_all = d[f].std(ddof=1)
        for name in ["group_HR", "group_MCI", "age_per_year", "quality"]:
            k = list(X.columns).index(name)
            tval = beta[k] / se[k]
            model.append({
                "feature": f, "term": name.replace("group_", "") + (
                    " minus LR (adjusted)" if name.startswith("group_") else ""),
                "estimate": beta[k], "ci95_low": beta[k] - tcrit * se[k],
                "ci95_high": beta[k] + tcrit * se[k], "p": 2 * stats.t.sf(abs(tval), df),
                # standardised difference: estimate in units of the feature's SD
                "estimate_in_sd": beta[k] / sd_all if name.startswith("group_") else np.nan,
                "n_model": len(d), "df_resid": df,
                "registered": ("R4 primary" if (f == "vessel_fraction" and name == "group_MCI")
                               else "not registered (covariate)" if name == "quality"
                               else "R5 secondary"),
            })
    return pd.DataFrame(means), pd.DataFrame(model)


def figure(means, out_base):
    """Group means with 95% CI for vessel fraction (aggregates only, no subject points)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m = means[means["feature"] == "vessel_fraction"].set_index("group").loc[GROUPS]
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    x = np.arange(len(GROUPS))
    colors = [BLUE, BLUE, ORANGE]
    for i, g in enumerate(GROUPS):
        ax.errorbar(x[i], 100 * m.loc[g, "mean"],
                    yerr=[[100 * (m.loc[g, "mean"] - m.loc[g, "ci95_low"])],
                          [100 * (m.loc[g, "ci95_high"] - m.loc[g, "mean"])]],
                    fmt="o", color=colors[i], capsize=4, markersize=6)
    ax.set_xticks(x, [f"{g}\n(n={int(m.loc[g, 'n_subjects'])})" for g in GROUPS])
    ax.set_ylabel("Large-vessel fraction (%)")
    ax.set_title("ARIAS pilot (exploratory)", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{out_base}.png", dpi=300)
    fig.savefig(f"{out_base}.svg")
    plt.close(fig)


def run(per_scan_csv, subjects_csv, out_dir):
    t, counts = subject_table(per_scan_csv, subjects_csv)
    means, model = analyse(t)
    commit = git_commit()
    means["git_commit"] = model["git_commit"] = commit
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    means.to_csv(out_dir / "groups_means.csv", index=False)
    model.to_csv(out_dir / "groups_model.csv", index=False)
    figure(means, out_dir / "groups_vessel_fraction")
    print("EXPLORATORY. Left/right reliability failed (ICC 0.02); treat as feasibility only.\n")
    print(f"subjects with masks: {counts['n_subjects_with_masks']}, joined to the table: "
          f"{counts['n_joined']}  ({t['group'].value_counts().to_dict()})\n")
    with pd.option_context("display.width", 160, "display.float_format", "{:.4g}".format):
        print(means.drop(columns="git_commit").to_string(index=False))
        print()
        print(model.drop(columns="git_commit").to_string(index=False))
    print(f"\nwrote {out_dir}/groups_means.csv, groups_model.csv, groups_vessel_fraction.png/.svg")
    return means, model


def smoke():
    rng = np.random.default_rng(0)
    scans, subj = [], []
    for k in range(45):
        s = f"101-{1000 + k}"
        g = GROUPS[k % 3]
        age = rng.integers(55, 85)
        person = 0.09 - 0.0004 * (age - 70) - (0.01 if g == "MCI" else 0)
        for eye in ("L", "R")[: 1 + (k % 4 != 0)]:
            scans.append({"scan_id": f"{s}_{eye}", "subject": s, "eye": eye, "error": "",
                          "vessel_fraction": person + rng.normal(0, 0.004),
                          "length_density_mm_inv": 2 + rng.normal(0, 0.2),
                          "mean_caliber_um": 41 + rng.normal(0, 2), QUALITY: rng.normal(30, 3)})
        subj.append({"subject": s, "group": g.lower() if k == 0 else g, "sex": "MF"[k % 2],
                     "age": str(age), "exclude": "x" if k == 44 else ""})
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        pd.DataFrame(scans).to_csv(tmp / "per_scan.csv", index=False)
        pd.DataFrame(subj).to_csv(tmp / "subjects.csv", index=False)
        means, model = run(tmp / "per_scan.csv", tmp / "subjects.csv", tmp / "reports")
        assert (tmp / "reports" / "groups_vessel_fraction.png").exists()
    r = model[(model.feature == "vessel_fraction") & (model.registered == "R4 primary")].iloc[0]
    assert r["n_model"] == 44 and r["ci95_high"] < 0, r      # built-in MCI drop is found
    print("SMOKE OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", default="6mm_res_unet_seed0")
    ap.add_argument("--subjects", default="private/arias_subjects_deid.csv")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--task-id", type=int, default=None, help="unused (single job)")
    args = ap.parse_args()
    if args.smoke:
        smoke()
        return
    from paths import ARIAS_OUT_ROOT
    subjects = Path(args.subjects)
    subjects = subjects if subjects.is_absolute() else REPO / subjects
    if not subjects.exists():
        sys.exit(f"{subjects} not found. Make it first: python scripts/deidentify_arias.py <raw sheet>")
    run(Path(ARIAS_OUT_ROOT) / args.tag / "per_scan.csv", subjects,
        REPO / "reports" / "arias_lv" / args.tag)


if __name__ == "__main__":
    main()
