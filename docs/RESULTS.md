# Results

The single source of truth for numbers. Every number on a slide or poster must trace to a
line here, and every line here to a CSV in `reports/` or a SLURM job. Newest first.

## Pre-registered comparisons

Write these BEFORE running the analysis. Anything not listed here is exploratory.

| ID | Dataset | Metric | Baseline | Variants | Test | Primary? | Registered |
|---|---|---|---|---|---|---|---|
| R1 | ROSE-1 raw | Dice | unet | res_unet | per-image paired t, Holm over 4 variants | yes | 2026-10-30 (git), after the exploratory September run on the same test set |
| R2 | ROSE-1 raw | Dice | unet | attention_unet, se_unet, att_res_unet | same family as R1 | no | 2026-10-30 (git), same caveat |
| R3 | OCTA-500 6 mm LV test (60) | Dice, fold ensemble, mean over seeds 0 to 2 per image | octa500_6mm_lv | octa500_6mm3mm_lv | per-image paired t, single comparison | yes, for E8a | confirmed by James 2026-12-16, before any 6 mm test scores were in reports/ |
| R4 | ARIAS y1 (6mm_res_unet_seed0 masks), subjects | vessel fraction, subject mean of available eyes | LR | MCI | OLS: feature ~ group + age + sex + mean B-scan quality; MCI minus LR coefficient, 95% CI, two-sided p | yes, but EXPLORATORY (L/R ICC 0.02 failed, E8b) | 2026-12-16, before group labels were joined to any mask output |
| R5 | same | length density, mean caliber; vessel fraction HR vs LR; age slope of vessel fraction | LR | HR, MCI | same model; no multiplicity correction, all labelled exploratory | no | 2026-12-16, same |

## Findings to date

Status key: **solid** (supported, caveats stated), **provisional** (needs E-item), **superseded**.

### ROSE-1 SVC, 9 test images, mean ± SD across 5 fold models

| Method | Raw Dice | Preprocessed Dice | Status |
|---|---|---|---|
| Classical (adaptive threshold, CV-tuned) | 0.633 ± 0.022 | 0.671 ± 0.028 | provisional (E3 nested CV) |
| U-Net | 0.774 ± 0.002 | 0.769 ± 0.002 | provisional (seeds, E4) |

- Deep learning beats classical by about 0.10 to 0.14 Dice. Solid in direction.
- Preprocessing (CLAHE + median) helps classical, slightly hurts U-Net. Provisional:
  params tuned with the classical scorer; confirm which tile size produced the
  preprocessed folder; E7 tests milder settings.
- Both methods: high specificity, lower sensitivity (thin vessels missed).
- Classical SD is over test images; U-Net SD is over fold models. Not comparable.

### Seeded ablation, rose1_seeds (2026-12, answers F2)

5 variants x raw/preprocessed x 3 seeds x 5 folds; 9 official test images. Sources:
`reports/rose1_seeds/summary_across_seeds.csv` (spread), `reports/rose1_seeds/stats_*.csv`
(paired tests from stats-compare; bootstrap CIs there undercover at n = 9, so t-based CIs
are quoted below). Status: **provisional** until the September discrepancy is explained.

| Condition | Model | Dice mean (15 runs) | SD all runs | SD folds | SD seed means | AP mean |
|---|---|---|---|---|---|---|
| raw | unet | 0.7684 | 0.0019 | 0.0019 | 0.0009 | 0.8602 |
| raw | attention_unet | 0.7677 | 0.0020 | 0.0021 | 0.0004 | 0.8579 |
| raw | res_unet | 0.7741 | 0.0023 | 0.0024 | 0.0008 | 0.8674 |
| raw | se_unet | 0.7619 | 0.0028 | 0.0029 | 0.0007 | 0.8552 |
| raw | att_res_unet | 0.7734 | 0.0022 | 0.0021 | 0.0011 | 0.8654 |
| preprocessed | unet | 0.7646 | 0.0017 | 0.0016 | 0.0006 | 0.8578 |
| preprocessed | attention_unet | 0.7639 | 0.0020 | 0.0017 | 0.0014 | 0.8555 |
| preprocessed | res_unet | 0.7709 | 0.0016 | 0.0016 | 0.0007 | 0.8653 |
| preprocessed | se_unet | 0.7597 | 0.0042 | 0.0038 | 0.0006 | 0.8523 |
| preprocessed | att_res_unet | 0.7694 | 0.0019 | 0.0020 | 0.0001 | 0.8625 |

- Seeds (F2): for Dice, training randomness is small next to fold-to-fold variation; error
  bars over folds x seeds are about the same as fold-only ones. Exception: attention_unet
  (preprocessed) sensitivity and precision vary more across seeds than folds. These SDs
  describe training variability on a fixed 9-image test set, not test-image sampling
  (SD of Dice across images is about 0.05).
- R1: res_unet vs unet, raw Dice +0.0056 (95% CI 0.0021 to 0.0092, t-based; `reports/rose1_seeds/ci_t.csv`), per-image
  paired t, n = 9, 3 seeds x 5 folds averaged, Holm over 4 variants p = 0.020; 8/9 images
  improved. Pre-specified after an exploratory run on the same test images, so not an
  independent confirmation. Gain comes from higher precision, lower sensitivity.
- R2: att_res_unet +0.0049 (Holm p = 0.020); se_unet -0.0065 (Holm p < 0.001);
  attention_unet -0.0007 (Holm p = 0.063, no detectable effect).
- Exploratory: preprocessed and AP comparisons point the same way. Preprocessing lowered
  Dice for every variant by 0.002 to 0.004 (8 or 9 of 9 images, uncorrected); CLAHE tile
  size unconfirmed and params tuned with the classical scorer.
- Every seeded mean is 0.004 to 0.010 Dice below the September single run below, far
  beyond the seed spread, so the shift is systematic. Evaluator and data unchanged; the
  September run has no config.json or commit, so the cause is unknown. Treat September
  absolute values as superseded. September SDs use ddof = 0, these use ddof = 1.
- Fold ensembles score 0.007 to 0.012 Dice higher than the single-fold mean (exploratory).

### FlexUNet ablation (ROSE-1, 5 variants x raw/preprocessed x 5 folds)

Test set (9 images), mean ± SD across the 5 fold models. Source: `reports/rose1_ablation/summary.csv`.

| Condition | Model | Dice | Sensitivity | Precision | AUPRC (trapz) |
|---|---|---|---|---|---|
| raw | unet | 0.7744 ± 0.0023 | 0.7587 ± 0.0110 | 0.7962 ± 0.0158 | 0.8658 ± 0.0009 |
| raw | attention_unet | 0.7732 ± 0.0021 | 0.7626 ± 0.0090 | 0.7888 ± 0.0128 | 0.8647 ± 0.0017 |
| raw | res_unet | 0.7802 ± 0.0008 | 0.7411 ± 0.0088 | 0.8287 ± 0.0100 | 0.8718 ± 0.0007 |
| raw | se_unet | 0.7720 ± 0.0041 | 0.7586 ± 0.0117 | 0.7915 ± 0.0182 | 0.8612 ± 0.0018 |
| raw | att_res_unet | 0.7799 ± 0.0018 | 0.7425 ± 0.0053 | 0.8261 ± 0.0062 | 0.8712 ± 0.0015 |
| preprocessed | unet | 0.7704 ± 0.0011 | 0.7498 ± 0.0097 | 0.7980 ± 0.0125 | 0.8618 ± 0.0020 |
| preprocessed | attention_unet | 0.7680 ± 0.0019 | 0.7624 ± 0.0087 | 0.7789 ± 0.0116 | 0.8615 ± 0.0020 |
| preprocessed | res_unet | 0.7758 ± 0.0009 | 0.7405 ± 0.0019 | 0.8199 ± 0.0040 | 0.8702 ± 0.0006 |
| preprocessed | se_unet | 0.7672 ± 0.0024 | 0.7652 ± 0.0047 | 0.7747 ± 0.0094 | 0.8603 ± 0.0013 |
| preprocessed | att_res_unet | 0.7737 ± 0.0017 | 0.7428 ± 0.0063 | 0.8126 ± 0.0071 | 0.8667 ± 0.0019 |

- Trade-off worth reporting: residual variants gain precision (+0.02 to +0.03 vs unet) and
  lose sensitivity (-0.01 to -0.02). Their Dice gain comes from fewer false positives, not
  from finding more vessels. Relevant to the loss-function experiment (E6).

- Residual connections: about +0.006 Dice over plain U-Net. Attention and SE: no clear effect.
- September fold-level paired t-tests (n = 5 folds, **unadjusted**): res_unet p = 0.016 (raw),
  0.002 (prep); att_res_unet p = 0.018 (raw), 0.063 (prep); attention and SE not different.
  **Superseded by E1** (per-image unit, Holm). Do not use "significant" until E1 is done.
- Null architecture effect matches OCTA-500 literature (U-Net 90.63, UNet++ 90.62,
  Attention U-Net 90.59 on capillaries, Li et al.).
- Only 5 of 8 flag combinations tested (E4 fills the gap).

### Grid search (ROSE-1, classical scorer, 5-fold CV on training images)

- CLAHE: best clip 2.0, tile 4, CV Dice 0.678.
- Adaptive threshold: best block 101, offset -30, CV Dice 0.679.
- Median kernel never swept (E2).

### Learning curve (E9): test score vs number of training images

res_unet, one model per (size, repeat), fixed validation and test sets, nested subsets.
Source: `reports/learning_curve/curve_summary.csv`, figure `reports/figures/learning_curve.png`.
Mean ± SD across repeats of the per-model test mean (6 mm: 60 test images, 3 repeats;
ROSE-1: 9 test images, 5 repeats). Commit 6ae06d6, SLURM arrays 10589364 and 10589421.

| Dataset | Train images | Dice | AP | Dice gain vs previous size (paired) |
|---|---|---|---|---|
| OCTA-500 6 mm LV | 10 | 0.866 ± 0.002 | 0.942 ± 0.002 | |
| OCTA-500 6 mm LV | 25 | 0.874 ± 0.002 | 0.949 ± 0.001 | +0.008 ± 0.004 |
| OCTA-500 6 mm LV | 50 | 0.879 ± 0.001 | 0.951 ± 0.001 | +0.005 ± 0.002 |
| OCTA-500 6 mm LV | 100 | 0.882 ± 0.000 | 0.955 ± 0.000 | +0.004 ± 0.001 |
| OCTA-500 6 mm LV | 200 | 0.887 ± 0.002 | 0.958 ± 0.001 | +0.004 ± 0.002 |
| ROSE-1 raw | 3 | 0.748 ± 0.003 | 0.843 ± 0.002 | |
| ROSE-1 raw | 6 | 0.759 ± 0.001 | 0.853 ± 0.003 | +0.011 ± 0.003 |
| ROSE-1 raw | 12 | 0.767 ± 0.001 | 0.861 ± 0.001 | +0.008 ± 0.001 |
| ROSE-1 raw | 24 | 0.775 ± 0.002 | 0.868 ± 0.001 | +0.008 ± 0.002 |

- Pre-specified readout: 6 mm Dice gain 100 to 200 images = +0.004 ± 0.002 (SD over 3 paired
  repeats); 59 of 60 test images improved (per-image mean over repeats). Descriptive only.
- With 10 images the 6 mm model already reaches 0.866, 98% of the 200-image Dice.
- Gains per doubling are small but have not reached zero in either dataset (no plateau
  within the range tested). Extrapolating past 200 images is a guess, not a result.
- At the largest size every repeat trains on the same images, so that error bar is seed
  variance only and is smaller than the subset-plus-seed spread at other sizes.
- Consistency: ROSE-1 24-image res_unet 0.7745 matches rose1_seeds res_unet raw 0.7741
  (k-fold, 3 seeds). Status: solid as a descriptive result. Tasks 1 to 34 were submitted
  twice; James confirmed on 2026-12-15 that every task of the second array (10589421) skipped.

### OCTA-500 6 mm large-vessel model for ARIAS (E8a, 2026-12)

Source: `reports/octa500_6mm_lv/` (commit 4a77e6b), stats `stats_r3_dice_ens.csv`.
res_unet, 5 folds x seeds 0 to 2 per training set, fixed 60-image 6 mm test set.

| Training set | Train images | Fold-ensemble Dice (mean over seeds) | Mean fold Dice | Seed SD of ensemble |
|---|---|---|---|---|
| 6 mm only | 240 | 0.8891 | 0.8847 | 0.0005 |
| 6 mm + 160 resized 3 mm | 400 | 0.8908 | 0.8867 | 0.0006 |

- **R3 (primary, pre-specified):** adding 160 resized 3 mm images raised fold-ensemble
  Dice by 0.0017 (95% CI 0.0012 to 0.0022, t-based; 47/60 images improved; per-image
  paired t, n = 60, p < 0.001). The per-image test treats the 3 trained ensembles per arm
  as fixed; the run-level test over 3 seeds per arm gives p = 0.058. Consistent but small,
  and it may reflect training-set size (240 vs 400; E9 shows about +0.004 per doubling)
  rather than anything specific to 3 mm images. Status: solid as stated.
- AP: +0.0013 (exploratory, not pre-registered).
- The deployed ARIAS model is still the 6 mm only seed-0 ensemble. Switching is a
  practical call that also needs the ARIAS checks below.

### ARIAS plausibility and left/right reliability (E8b, 2026-12, pilot)

Source: `reports/arias_lv/6mm_res_unet_seed0/`. Heidelberg, year 1. 41 subjects with
.h5 files (5 of the 46 have none), 75 scans (34 subjects with both eyes). 0 errors,
0 layer-slab failures. The de-identified exclusion table was not applied yet (A0 todo).

- **Plausibility (passed):** predicted vessel fraction 8.8% ± 1.4% (range 5.7% to 11.3%),
  vs 9.2% for the OCTA-500 6 mm labels and 9.1% for the same model on the OCTA-500 test
  set. 0 scans outside half to double of the label mean. This shows the masks hold about
  the right amount of vessel, not that the vessels are in the right place.
- **Left/right agreement (FAILED):** ICC(1,1) 0.02 for vessel fraction (Pearson r 0.005,
  34 pairs); 0.03 length density; 0.10 caliber. The mean left/right gap (0.016, 18% of
  the mean) is larger than the between-subject SD (0.010). As measured, a person's two
  eyes share almost no signal, so group comparisons would mostly compare noise.
  **Blocks E8 group analyses until explained.**
- Vessel fraction vs mean B-scan quality: Spearman -0.42 (scan level, eyes not clustered).
  The SNR fields hold one value for all 73 scans that have them, so they carry no information.
- Blinded visual rating (15 scans): not done yet. Masks were checked for amount, not placement.

### ARIAS left/right diagnostics (E8c, 2026-12-16)

Source: `reports/arias_lv/6mm_res_unet_seed0/reliability.csv`, 34 subjects with both eyes.

| Metric | ICC raw (95% CI) | ICC quality-adjusted | ICC, 12 pairs both eyes above median quality |
|---|---|---|---|
| Vessel fraction | 0.02 (-0.31 to 0.35) | 0.12 (-0.22 to 0.43) | 0.19 (-0.39 to 0.67) |
| Length density | 0.03 | 0.15 | 0.14 |
| Mean caliber | 0.10 | 0.09 | 0.32 |

- The ICC CIs overlap almost completely, so the rise after adjustment is not evidence by itself.
- Signed left minus right vessel fraction tracks left minus right B-scan quality (Spearman
  -0.61; length density -0.63): the better-quality eye shows less vessel. Scan quality is a
  likely contributor (exploratory). Quality itself agrees between eyes (ICC 0.56).
- No systematic right vs left difference (p = 0.85).
- This is eye-to-eye agreement, not test-retest reliability; true eye differences lower it too.
- Status: E8c not passed. Next: blinded rating, then label-blind pipeline fixes judged by L/R ICC.

### ARIAS exploratory group comparison (R4/R5, 2026-12-16, pilot)

Source: `reports/arias_lv/6mm_res_unet_seed0/groups_{means,model}.csv`. 46 enrolled, 41 with
scans (15 LR, 13 HR, 13 MCI); 39 in the adjusted model (2 missing covariates). Subject means
of available eyes. Exclusion review (A0) still pending. Heidelberg Spectralis, year 1.

- **R4 (primary, exploratory):** MCI minus LR vessel fraction, adjusted for age, sex and
  B-scan quality: -0.68 percentage points (95% CI -1.65 to +0.29), p = 0.16. Unadjusted
  difference of group means: -0.13 pp. The adjusted estimate depends on the covariates.
  Underpowered: about -0.6 SD with a CI that does not rule out a moderate or large effect.
- R5 (secondary): HR minus LR vessel fraction -0.06 pp (p = 0.90); length density and caliber
  differences all p > 0.18. Age slope +0.056 pp per year (p = 0.15), opposite to the
  expected direction, which fits a noisy measurement.
- Quality coefficient (not registered): -0.24 pp per unit, p = 0.027. Exploratory only.
- Status: no detectable group difference; not interpretable until E8c passes.

### Cross-dataset and ARIAS

- ROSE-1 to OCTA-500 transfer is poor; attributed to label granularity (GT_Capillary is
  model-generated), not domain shift. Provisional until E5's label-swap experiment.
- OCTA-500 6 mm large-vessel res_unet: Dice 0.88 in domain (SLURM 4380271).
  Transfers to ARIAS without fine-tuning (qualitative: arcades traced continuously).
- ROSE-1 model over-estimates vessel width on ARIAS (3 mm to 6 mm caliber mismatch).

## Run log (for setting SLURM time limits)

| Date | Experiment | Config | GPU | Minutes per fold | Notes |
|---|---|---|---|---|---|
| 2026-12-15 | octa500_6mm_lv | res_unet, 6 mm only, 240 train | Oscar gpu | 5 to 6 | 25 to 30 min per 5-fold task |
