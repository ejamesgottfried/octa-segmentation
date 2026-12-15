"""Segment large vessels in every ARIAS scan with the OCTA-500 6 mm model (deck pipeline A, step 2).

For each .h5 volume: ILM..OPL maximum projection -> 0..255 -> resize 11.55 to 15 um/px
(512 -> 394 px) -> reflect-pad to 400 -> fold-ensemble prediction -> crop to 394 ->
threshold 0.5 -> vessel fraction, area (mm^2), length (mm), length density, caliber.
See src/arias.py for each step.

PRIVACY (CLAUDE.md): this script never prints file or folder names other than the
de-identified subject code. Every per-scan output goes under private/arias_out/<tag>/,
which is gitignored. The one file that links scan ids back to source paths is
manifest_PRIVATE.csv in that folder: keep it on Oscar, never copy it into the repo.

Outputs in private/arias_out/<tag>/:
    config.json             model dir, checkpoints, settings, git commit
    manifest_PRIVATE.csv    scan_id -> source path (Oscar only)
    per_scan.csv            scan_id, subject, eye, metrics (no paths)
    projection/<scan>.png   native 512 px en face projection, 0..255
    input15/<scan>.png      the 394 px image the model saw
    prob/<scan>.png         ensemble probability x 255
    mask/<scan>.png         binary mask (255 = vessel), 394 px at 15 um/px
    overlay/<scan>.png      mask over image, for visual checks

Usage (from the repo root):
    python scripts/arias_segment.py --structure    # names/shapes of one file + file counts
    python scripts/arias_segment.py --smoke        # laptop CPU, synthetic volumes
    python scripts/arias_segment.py                # all scans (what the sbatch runs)
    python scripts/arias_segment.py --model-dir results/octa500_6mm_lv/<config_id> --tag mytag
"""

import argparse
import json
import re
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

import cv2
import numpy as np
import pandas as pd

import arias

DEFAULT_MODEL_DIR = "results/octa500_6mm_lv/dataset-octa500_6mm_lv__model-res_unet__seed-0"
DEFAULT_TAG = "6mm_res_unet_seed0"
SUBJECT_RE = re.compile(r"\d{3}-\d{4}")    # de-identified study code, e.g. 101-1003
SUBDIRS = ("projection", "input15", "prob", "mask", "overlay")


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       cwd=REPO, text=True).strip()
    except Exception:
        return "unknown"


# ------------------------------------------------------------------ inventory
def find_scans(scan_dir):
    """All .h5 files under scan_dir/<subject folder>/..., with the subject code taken
    from the folder name. Returns (scans, counts). Nothing is printed here."""
    scan_dir = Path(scan_dir)
    scans, counts = [], {"subject_folders": 0, "h5": 0, "skipped_no_subject_code": 0,
                         "other_files": 0, "id_mismatch_flags": 0}
    for folder in sorted(p for p in scan_dir.iterdir() if p.is_dir()):
        m = SUBJECT_RE.search(folder.name)
        files = sorted(p for p in folder.rglob("*") if p.is_file())
        h5s = [p for p in files if p.suffix.lower() == ".h5"]
        counts["other_files"] += len(files) - len(h5s)
        if not m:
            counts["skipped_no_subject_code"] += len(h5s)
            continue
        counts["subject_folders"] += 1
        for p in h5s:
            # A different study code inside the file name hints at a mixed-up folder
            # (known issue for one HR subject). Flag it; the file is still processed.
            other = [c for c in SUBJECT_RE.findall(p.name) if c != m.group(0)]
            counts["id_mismatch_flags"] += bool(other)
            scans.append({"subject": m.group(0), "path": p, "id_mismatch": bool(other)})
            counts["h5"] += 1
    return scans, counts


def assign_scan_ids(scans, eye_key=None):
    """Give each scan a de-identified id: <subject>_<L|R> from the file's own metadata,
    or <subject>_e1 / _e2 by sorted file order when laterality is not found."""
    import h5py
    by_subject = {}
    for s in scans:
        with h5py.File(s["path"], "r") as f:
            eye, src = arias.find_laterality(f, key=eye_key)
        s["eye"], s["eye_source"] = (eye, f"h5:{src}") if eye else (None, "file order")
        by_subject.setdefault(s["subject"], []).append(s)
    for subj, items in by_subject.items():
        used = set()
        for i, s in enumerate(items, 1):
            eye = s["eye"] or f"e{i}"
            sid = f"{subj}_{eye}"
            k = 2
            while sid in used:           # same eye twice (duplicate scan): _R_2, ...
                sid = f"{subj}_{eye}_{k}"
                k += 1
            used.add(sid)
            s["eye"], s["scan_id"] = eye, sid
    return scans


def print_structure(scan_dir):
    """Counts of folders/files, and the internal layout (names, shapes, dtypes,
    attribute NAMES only, never values) of the first .h5 file."""
    import h5py
    scans, counts = find_scans(scan_dir)
    print("Inventory:", json.dumps(counts))
    per_subj = pd.Series([s["subject"] for s in scans]).value_counts()
    print("Scans per subject folder (how many folders have k scans):",
          per_subj.value_counts().sort_index().to_dict())
    if not scans:
        return
    print("\nLayout of the first file (values are NOT shown):")
    with h5py.File(scans[0]["path"], "r") as f:
        if f.attrs:
            print("  / attrs:", sorted(f.attrs))

        def show(name, obj):
            kind = (f"dataset shape={obj.shape} dtype={obj.dtype}"
                    if isinstance(obj, h5py.Dataset) else "group")
            print(f"  {name}: {kind}")
            if obj.attrs:
                print(f"      attrs: {sorted(obj.attrs)}")
        f.visititems(show)
        eye, src = arias.find_laterality(f)
        print(f"\nLaterality found automatically: {'yes, at ' + src if eye else 'no'}")

    # Header summary over ALL files: counts and ranges only, never per-file values.
    eyes, metas = [], []
    for s in scans:
        with h5py.File(s["path"], "r") as f:
            eyes.append(arias.find_laterality(f)[0] or "unknown")
            metas.append(arias.read_scan_meta(f))
    print("\nLaterality over all files:", pd.Series(eyes).value_counts().to_dict())
    m = pd.DataFrame(metas)
    print("Header fields over all files (n found, min, median, max):")
    for c in m.columns:
        v = m[c].dropna()
        if len(v):
            print(f"  {c:20s} n={len(v):3d}  {v.min():.4g}  {v.median():.4g}  {v.max():.4g}")
        else:
            print(f"  {c:20s} not found")
    srcs = [arias.pixel_size_um(r)[1] for r in metas]
    print("Pixel size source:", pd.Series(srcs).value_counts().to_dict())


# ------------------------------------------------------------------ one scan
def process_scan(scan, models, out, device, src_um, codes):
    """Projection -> mask -> metrics for one scan. Images are written under `out`.
    src_um=None: pixel size from the file header (arias.pixel_size_um), else that value."""
    import h5py
    sid = scan["scan_id"]
    with h5py.File(scan["path"], "r") as f:
        meta = arias.read_scan_meta(f)
        octa, lyr = f["octa"], f["r1/lyr"]
        assert octa.shape == lyr.shape, f"{sid}: octa {octa.shape} vs lyr {lyr.shape}"
        proj = arias.max_projection(octa, lyr, codes=codes)
    if src_um is None:
        src_um, scale_source = arias.pixel_size_um(meta)
    else:
        scale_source = "command line"
    # Share of en face pixels with no voxel inside the ILM..OPL slab: high values mean
    # the layer segmentation failed, so the projection (and the mask) is unreliable.
    empty_frac = float((proj == 0).mean())
    proj_u8 = arias.to_uint8(proj)
    img15 = arias.resize_to_target(proj_u8, src_um=src_um)
    prob = arias.predict_ensemble(models, img15, device=device)
    mask = (prob > arias.THRESHOLD).astype(np.uint8)

    cv2.imwrite(str(out / "projection" / f"{sid}.png"), proj_u8)
    cv2.imwrite(str(out / "input15" / f"{sid}.png"), img15)
    cv2.imwrite(str(out / "prob" / f"{sid}.png"), np.round(prob * 255).astype(np.uint8))
    cv2.imwrite(str(out / "mask" / f"{sid}.png"), mask * 255)
    cv2.imwrite(str(out / "overlay" / f"{sid}.png"), arias.overlay(img15, mask))
    return {"slab_empty_frac": empty_frac, "src_h": proj.shape[0], "src_w": proj.shape[1],
            "src_um_per_px": src_um, "scale_source": scale_source, **meta,
            "h15": img15.shape[0], "w15": img15.shape[1], "mean_prob": float(prob.mean())}


def run(scan_dir, model_dir, out, device="cpu", src_um=None,
        codes=arias.ILM_OPL_CODES, eye_key=None, force=False, tag=DEFAULT_TAG):
    import torch
    models, ckpt_names = arias.load_fold_models(model_dir, device)
    print(f"model: {len(models)} fold checkpoints from {model_dir}", flush=True)
    scans, counts = find_scans(scan_dir)
    print("inventory:", json.dumps(counts), flush=True)
    assign_scan_ids(scans, eye_key=eye_key)

    out.mkdir(parents=True, exist_ok=True)
    for d in SUBDIRS:
        (out / d).mkdir(exist_ok=True)
    (out / "config.json").write_text(json.dumps({
        "model_dir": str(model_dir), "checkpoints": ckpt_names, "tag": tag,
        "src_um_per_px": src_um or "from header, else 11.55", "target_um_per_px": arias.TARGET_UM_PER_PX,
        "layer_codes": list(codes), "projection": "max", "threshold": arias.THRESHOLD,
        "intensity_percentiles": [arias.LOW_PCT, arias.HIGH_PCT], "n_scans": len(scans),
        "inventory": counts, "git_commit": git_commit(), "host": socket.gethostname(),
        "torch": torch.__version__, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, indent=2))
    # The only file with source paths. Private folder, Oscar only.
    pd.DataFrame([{"scan_id": s["scan_id"], "source_path": str(s["path"])} for s in scans]
                 ).to_csv(out / "manifest_PRIVATE.csv", index=False)

    rows = []
    for i, s in enumerate(scans, 1):
        sid = s["scan_id"]
        meta_path = out / "mask" / f"{sid}.json"
        t0 = time.time()
        try:
            if meta_path.exists() and not force:
                extra = json.loads(meta_path.read_text())
                status = "skip (done)"
            else:
                extra = process_scan(s, models, out, device, src_um, codes)
                meta_path.write_text(json.dumps(extra))
                status = "ok"
            mask = cv2.imread(str(out / "mask" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE) > 127
            rows.append({"scan_id": sid, "subject": s["subject"], "eye": s["eye"],
                         "eye_source": s["eye_source"], "id_mismatch": s["id_mismatch"],
                         **extra, **arias.vessel_metrics(mask), "error": ""})
        except Exception as e:  # noqa: BLE001  (one bad file must not stop the cohort)
            status = f"ERROR {type(e).__name__}"
            rows.append({"scan_id": sid, "subject": s["subject"], "eye": s["eye"],
                         "eye_source": s["eye_source"], "id_mismatch": s["id_mismatch"],
                         "error": f"{type(e).__name__}: {str(e)[:200]}"})
        print(f"[{i}/{len(scans)}] {sid}: {status} ({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / "per_scan.csv", index=False)
    n_err = int((df["error"] != "").sum())
    print(f"\nwrote {out / 'per_scan.csv'}: {len(df)} scans, {n_err} errors", flush=True)
    if n_err:
        print("Errors (scan ids only):", df.loc[df["error"] != "", ["scan_id", "error"]]
              .to_string(index=False), flush=True)
    return df


# ------------------------------------------------------------------ smoke test
def make_fake_cohort(root, n_subjects=3, size=64, depth=20):
    """Tiny synthetic .h5 volumes in the ARIAS layout (octa + r1/lyr, depth on axis 2)."""
    import h5py
    rng = np.random.default_rng(0)
    for k in range(n_subjects):
        d = root / f"101-{1000 + k}-y1"
        d.mkdir(parents=True)
        for j, eye in enumerate(("OD", "OS")[: 2 if k else 1]):   # subject 0 has one eye
            vessels = np.zeros((size, size), np.float32)
            for _ in range(4):
                p1, p2 = rng.integers(0, size, 2), rng.integers(0, size, 2)
                cv2.line(vessels, tuple(map(int, p1)), tuple(map(int, p2)), 1.0, 2)
            octa = rng.normal(0.2, 0.05, (size, size, depth)).astype(np.float32)
            octa[:, :, 5:12] += vessels[:, :, None]
            lyr = np.zeros((size, size, depth), np.uint8)
            lyr[:, :, 4:14] = 5                          # a slab with code 5 (inside 2..8)
            with h5py.File(d / f"scan{j}.h5", "w") as f:
                f["octa"] = octa
                f.create_group("r1")["lyr"] = lyr
                if k < 2:   # Heidelberg-style header: eye as uint16 char codes, sizes in mm
                    hdr = f.create_group("p1/hdrAng")
                    hdr["ScanPosition"] = np.array([[ord(c)] for c in eye + "\0\0"], np.uint16)
                    hdr["ScaleX"] = np.array([[0.01155]])
                    hdr["Distance"] = np.array([[0.01155]])
                    f.create_group("p1/hdrBscanAng")["Quality"] = np.full((size, 1), 30.0, np.float32)
                else:       # no header: laterality from the generic search, default scale
                    f.attrs["ScanEye"] = eye


def make_fake_models(model_dir, n=2):
    import torch
    from model import build_model
    model_dir.mkdir(parents=True)
    kw = {"in_channels": 1, "num_classes": 1, "features": (8, 16, 32, 64)}
    for k in range(1, n + 1):
        torch.manual_seed(k)
        m = build_model("res_unet", **kw)
        torch.save({"model_name": "res_unet", "model_kwargs": kw, "state_dict": m.state_dict()},
                   model_dir / f"best_model_fold{k}.pth")


def smoke():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        make_fake_cohort(tmp / "scans")
        make_fake_models(tmp / "model")
        print_structure(tmp / "scans")
        out = tmp / "out"
        df = run(tmp / "scans", tmp / "model", out)
        assert len(df) == 5 and (df["error"] == "").all(), df
        assert set(df["eye"]) == {"L", "R"}, df["eye"].tolist()
        assert (df["h15"] == 49).all()            # 64 px * 11.55 / 15 = 49.3
        assert set(df["scale_source"]) == {"header", "default (no header scale)"}
        df2 = run(tmp / "scans", tmp / "model", out)   # second run resumes (skips)
        assert df2["vessel_fraction"].tolist() == df["vessel_fraction"].tolist()
        # sanity step on the same output, so its smoke test covers the real format
        import arias_sanity
        arias_sanity.run(out, reports_dir=tmp / "reports", n_blind=3, reference=None)
    print("SMOKE OK", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR,
                    help="folder with best_model_fold*.pth (relative to the repo or absolute)")
    ap.add_argument("--tag", default=DEFAULT_TAG, help="output folder name under private/arias_out/")
    ap.add_argument("--src-um-per-px", type=float, default=None,
                    help="force this pixel size; default reads ScaleX/Distance from each "
                         "file header, falling back to 11.55")
    ap.add_argument("--codes", type=int, nargs=2, default=list(arias.ILM_OPL_CODES),
                    help="first and last r1/lyr code of the slab (default 2 8 = ILM..OPL)")
    ap.add_argument("--eye-key", default=None,
                    help="where laterality lives, e.g. 'meta/ScanEye' or 'meta@eye' (else auto)")
    ap.add_argument("--structure", action="store_true", help="print file layout and counts, exit")
    ap.add_argument("--smoke", action="store_true", help="synthetic run on CPU")
    ap.add_argument("--force", action="store_true", help="redo scans that already have a mask")
    ap.add_argument("--task-id", type=int, default=None,
                    help="accepted for the SLURM convention; this script is one job, ignore")
    args = ap.parse_args()

    if args.smoke:
        sys.path.insert(0, str(REPO / "scripts"))
        smoke()
        return
    from paths import ARIAS_SCAN_DIR, ARIAS_OUT_ROOT
    if args.structure:
        print_structure(ARIAS_SCAN_DIR)
        return
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_dir = Path(args.model_dir)
    model_dir = model_dir if model_dir.is_absolute() else REPO / model_dir
    print(f"device: {device}", flush=True)
    run(ARIAS_SCAN_DIR, model_dir, Path(ARIAS_OUT_ROOT) / args.tag, device=device,
        src_um=args.src_um_per_px, codes=tuple(args.codes), eye_key=args.eye_key,
        force=args.force, tag=args.tag)


if __name__ == "__main__":
    main()
