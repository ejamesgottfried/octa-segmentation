"""ARIAS inference helpers: en face projection, 15 um/px resizing, fold-ensemble
prediction, and vessel measurements in mm.

Pipeline A, steps 1 to 2 of the 11/05/2026 deck (docs/ROADMAP.md, E8):

    .h5 volume -> max projection ILM to OPL (layer codes 2..8, like OCTA-500's
    OCTA(ILM_OPL), which is a maximum projection, Li et al. 2020)
    -> scale intensities to 0..255 -> resize 11.55 -> 15 um/px (512 -> 394 px)
    -> reflect-pad to 400 -> fold-ensemble U-Net -> crop back to 394 -> threshold 0.5
    -> vessel fraction, area (mm^2), skeleton length (mm), mean caliber (um)

PRIVACY: nothing in this module prints or returns file names, attribute values or
anything identifying. Callers decide where outputs go (always under private/).
"""

import math
from pathlib import Path

import cv2
import numpy as np

# ----------------------------------------------------------------- constants
SRC_UM_PER_PX = 11.55        # ARIAS Heidelberg, about 5.9 mm over 512 px (docs/DATA.md)
TARGET_UM_PER_PX = 15.0      # OCTA-500 6 mm: 6 mm / 400 px
ILM_OPL_CODES = (2, 8)       # r1/lyr codes ILM..OPL, inclusive (docs/DATA.md)
# Intensity scaling: clip at these percentiles of the projection, then map to 0..255.
# Percentiles instead of min/max so a few hot pixels cannot squash the contrast.
LOW_PCT, HIGH_PCT = 1.0, 99.5
THRESHOLD = 0.5              # fixed, same as every other evaluation in the repo


# ------------------------------------------------------------- projection
def max_projection(octa_ds, lyr_ds, codes=ILM_OPL_CODES, rows_per_chunk=32):
    """Maximum OCTA value per (x, y) inside the layer slab, depth on axis 2.

    octa_ds, lyr_ds: h5py datasets (or numpy arrays) of shape (H, W, D).
    Reads `rows_per_chunk` rows at a time (32 x 512 x 496 float32 is about 32 MB)
    so the whole 0.5 GB volume never sits in memory at once.
    Pixels with no voxel inside the slab get 0.
    """
    h, w, _ = octa_ds.shape
    lo, hi = codes
    out = np.zeros((h, w), np.float32)
    for r in range(0, h, rows_per_chunk):
        octa = np.asarray(octa_ds[r:r + rows_per_chunk], dtype=np.float32)
        lyr = np.asarray(lyr_ds[r:r + rows_per_chunk])
        in_slab = (lyr >= lo) & (lyr <= hi)
        # -inf outside the slab so it never wins the max; then empty columns -> 0
        block = np.where(in_slab, octa, -np.inf).max(axis=2)
        out[r:r + rows_per_chunk] = np.where(np.isfinite(block), block, 0.0)
    return out


def to_uint8(proj, low_pct=LOW_PCT, high_pct=HIGH_PCT):
    """Percentile-clip a float projection and map it to 0..255 (what the model saw
    in training: 8-bit OCTA-500 .bmp files, divided by 255 at load time)."""
    lo, hi = np.percentile(proj, [low_pct, high_pct])
    scaled = (np.clip(proj, lo, hi) - lo) / max(hi - lo, 1e-8)
    return np.round(scaled * 255).astype(np.uint8)


def resize_to_target(img, src_um=SRC_UM_PER_PX, dst_um=TARGET_UM_PER_PX):
    """Resize so one pixel covers dst_um micrometres (512 px at 11.55 um -> 394 px).
    INTER_AREA averages pixels when shrinking, which avoids aliasing."""
    h, w = img.shape
    scale = src_um / dst_um
    size = (int(round(w * scale)), int(round(h * scale)))   # cv2 wants (width, height)
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def pad_to_multiple(img, multiple=16):
    """Reflect-pad to the next multiple of 16 (the U-Net halves the size 4 times).
    Returns the padded image and the (top, left, h, w) box to crop back to."""
    h, w = img.shape
    ph, pw = (-h) % multiple, (-w) % multiple
    top, left = ph // 2, pw // 2
    padded = cv2.copyMakeBorder(img, top, ph - top, left, pw - left, cv2.BORDER_REFLECT_101)
    return padded, (top, left, h, w)


def crop(arr, box):
    top, left, h, w = box
    return arr[top:top + h, left:left + w]


# -------------------------------------------------------------- laterality
_LEFT = {"l", "os", "left", "oculus sinister"}
_RIGHT = {"r", "od", "right", "oculus dexter"}


# Heidelberg .vol headers store laterality as ScanPosition, a 4-character text field
# ("OD" or "OS"). The MATLAB export saved it as a (4, 1) uint16 array of character codes.
DEFAULT_EYE_KEYS = ("p1/hdrAng/ScanPosition", "p1/hdr/ScanPosition")


def _norm_eye(value):
    if isinstance(value, bytes):
        value = value.decode(errors="ignore")
    if isinstance(value, np.ndarray) and value.dtype.kind in "ui" and value.size > 1:
        # character codes -> text, e.g. [79, 68, 0, 0] -> "OD"
        value = "".join(chr(int(c)) for c in value.ravel() if 0 < int(c) < 128)
    if isinstance(value, np.ndarray) and value.size == 1:
        return _norm_eye(value.item())
    if isinstance(value, str):
        v = value.strip().lower()
        if v in _LEFT:
            return "L"
        if v in _RIGHT:
            return "R"
    return None


def find_laterality(h5file, key=None):
    """Return ("L" or "R", where it was found) or (None, None).

    If `key` is given ("group/name" for a dataset, or "group/name@attr" for an
    attribute) only that is read. Otherwise DEFAULT_EYE_KEYS (Heidelberg ScanPosition)
    are tried first, then every attribute and small dataset whose name contains "eye"
    or "lateral". Values are never printed or returned raw, only the normalised L/R.
    """
    import h5py

    def read(obj_name, attr=None):
        obj = h5file[obj_name] if obj_name else h5file
        if attr is not None:
            return obj.attrs[attr]
        return obj[()]

    if key:
        name, _, attr = key.partition("@")
        try:
            return _norm_eye(read(name, attr or None)), key
        except KeyError:
            return None, None

    for k in DEFAULT_EYE_KEYS:
        if k in h5file:
            try:
                eye = _norm_eye(h5file[k][()])
            except Exception:  # noqa: BLE001
                eye = None
            if eye:
                return eye, k

    candidates = []

    def visit(name, obj):
        for a in obj.attrs:
            if "eye" in a.lower() or "lateral" in a.lower():
                candidates.append((name, a))
        if isinstance(obj, h5py.Dataset) and obj.size <= 16:
            leaf = name.rsplit("/", 1)[-1].lower()
            if "eye" in leaf or "lateral" in leaf:
                candidates.append((name, None))

    for a in h5file.attrs:  # root attributes
        if "eye" in a.lower() or "lateral" in a.lower():
            candidates.append(("", a))
    h5file.visititems(visit)
    for name, attr in candidates:
        try:
            eye = _norm_eye(read(name, attr))
        except Exception:  # noqa: BLE001  (odd dtypes: just try the next candidate)
            eye = None
        if eye:
            return eye, f"{name}@{attr}" if attr else name
    return None, None


# ------------------------------------------------------------ scan metadata
# Only these numeric header fields are ever read (whitelist). Identifying fields in the
# same headers (PatientID, DOB, VisitDate, ID, ...) are never touched.
# Heidelberg .vol meaning: ScaleX = width of one A-scan in mm, Distance = spacing
# between B-scans in mm, ScaleZ = depth of one pixel in mm.
_META_KEYS = {
    "scale_x_um": ("p1/hdrAng/ScaleX", "p1/hdr/ScaleX"),
    "bscan_spacing_um": ("p1/hdrAng/Distance", "p1/hdr/Distance"),
    "scale_z_um": ("p1/hdrAng/ScaleZ", "p1/hdr/ScaleZ"),
    "snr": ("p1/opt/snr",),
    "snr_ang": ("p1/opt/snrAng",),
}
_QUALITY_KEYS = ("p1/hdrBscanAng/Quality", "p1/hdrBscan/Quality")


def read_scan_meta(h5file):
    """Pixel sizes (um) and quality numbers for one scan. Missing fields -> NaN.

    bscan_quality_mean / _min: the device's per-B-scan quality score, averaged / worst.
    """
    meta = {}
    for name, keys in _META_KEYS.items():
        meta[name] = float("nan")
        for k in keys:
            if k in h5file:
                v = float(np.asarray(h5file[k][()]).ravel()[0])
                meta[name] = v * 1000 if name.endswith("_um") else v   # mm -> um
                break
    meta["bscan_quality_mean"] = meta["bscan_quality_min"] = float("nan")
    for k in _QUALITY_KEYS:
        if k in h5file:
            q = np.asarray(h5file[k][()], dtype=float).ravel()
            meta["bscan_quality_mean"], meta["bscan_quality_min"] = float(q.mean()), float(q.min())
            break
    return meta


def pixel_size_um(meta, default=SRC_UM_PER_PX, tolerance=0.02):
    """En face pixel size for resizing: the mean of A-scan width and B-scan spacing
    when both are in the header and agree within 2% (square pixels), else `default`.
    Returns (um_per_px, source) where source says which was used."""
    x, y = meta.get("scale_x_um", float("nan")), meta.get("bscan_spacing_um", float("nan"))
    if np.isfinite(x) and np.isfinite(y) and x > 0 and y > 0:
        if abs(x - y) / ((x + y) / 2) <= tolerance:
            return (x + y) / 2, "header"
        return default, "default (header pixels not square)"
    return default, "default (no header scale)"


# --------------------------------------------------------------- prediction
def load_fold_models(model_dir, device="cpu"):
    """All best_model_fold*.pth in model_dir, built from their saved model_name/kwargs."""
    import torch
    from model import build_model
    ckpts = sorted(Path(model_dir).glob("best_model_fold*.pth"),
                   key=lambda p: int(p.stem.replace("best_model_fold", "")))
    if not ckpts:
        raise FileNotFoundError(f"no best_model_fold*.pth in {model_dir}")
    models = []
    for c in ckpts:
        ck = torch.load(c, map_location=device)
        if not (isinstance(ck, dict) and "state_dict" in ck):
            raise ValueError(f"{c.name} is an old-format checkpoint (no model_name); "
                             "retrain or wrap it with remap_legacy_state_dict first")
        m = build_model(ck["model_name"], **ck["model_kwargs"]).to(device)
        m.load_state_dict(ck["state_dict"])
        m.eval()
        models.append(m)
    return models, [c.name for c in ckpts]


def predict_ensemble(models, img_u8, device="cpu"):
    """Mean sigmoid probability over the fold models, at img_u8's own size.
    Input scaling matches OCTADataset: uint8 / 255."""
    import torch
    padded, box = pad_to_multiple(img_u8)
    x = torch.from_numpy(padded.astype(np.float32) / 255.0)[None, None].to(device)
    with torch.no_grad():
        probs = [torch.sigmoid(m(x)).cpu().numpy()[0, 0] for m in models]
    return crop(np.mean(probs, axis=0), box)


# ------------------------------------------------------------- measurements
def skeleton_length_px(skel):
    """Length of a 1-px-wide skeleton in pixel units: each pair of 8-connected
    skeleton pixels adds 1 (side by side) or sqrt(2) (diagonal). Simple and
    standard; it slightly over-counts at branch points."""
    s = skel.astype(bool)
    orth = (s[:, :-1] & s[:, 1:]).sum() + (s[:-1, :] & s[1:, :]).sum()
    diag = (s[:-1, :-1] & s[1:, 1:]).sum() + (s[:-1, 1:] & s[1:, :-1]).sum()
    return float(orth + math.sqrt(2) * diag)


def vessel_metrics(mask, um_per_px=TARGET_UM_PER_PX):
    """Physical vessel measurements from a binary mask at um_per_px.

    vessel_fraction        share of pixels that are vessel (compare with ~8% for
                           OCTA-500 large-vessel labels)
    vessel_area_mm2        vessel pixels x pixel area
    field_area_mm2         whole image area
    vessel_length_mm       skeleton length
    length_density_mm_inv  vessel length per mm^2 of field (mm / mm^2)
    mean_caliber_um        area / length, a rough average vessel width
    """
    from skimage.morphology import skeletonize
    mask = mask.astype(bool)
    mm = um_per_px / 1000.0
    area_px = float(mask.sum())
    length_px = skeleton_length_px(skeletonize(mask)) if area_px else 0.0
    field = mask.size * mm * mm
    length_mm = length_px * mm
    return {
        "vessel_fraction": area_px / mask.size,
        "vessel_area_mm2": area_px * mm * mm,
        "field_area_mm2": field,
        "vessel_length_mm": length_mm,
        "length_density_mm_inv": length_mm / field,
        "mean_caliber_um": (area_px / length_px * um_per_px) if length_px else float("nan"),
    }


def overlay(img_u8, mask):
    """Grey image with the mask in orange (#E69F00) for visual rating."""
    rgb = cv2.cvtColor(img_u8, cv2.COLOR_GRAY2BGR).astype(np.float32)
    orange_bgr = np.array([0, 159, 230], np.float32)
    m = mask.astype(bool)
    rgb[m] = 0.55 * rgb[m] + 0.45 * orange_bgr
    return rgb.astype(np.uint8)
