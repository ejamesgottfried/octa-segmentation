"""CPU checks for the ARIAS pipeline helpers (src/arias.py) and the 15 um/px resizing
in src/dataset.py. Synthetic data only. Run: python -m pytest tests/ -q"""

import math
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import cv2
import numpy as np
import pytest

import arias
from dataset import rescale_pair, OCTA500_3MM_UM_PER_PX


def test_arias_resizes_512_to_394_and_pads_to_400():
    img = np.random.default_rng(0).integers(0, 255, (512, 512), dtype=np.uint8)
    small = arias.resize_to_target(img)
    assert small.shape == (394, 394)              # 512 * 11.55 / 15 = 394.2
    padded, box = arias.pad_to_multiple(small)
    assert padded.shape == (400, 400)
    assert np.array_equal(arias.crop(padded, box), small)   # crop undoes the padding


def test_max_projection_uses_only_the_slab():
    octa = np.zeros((4, 4, 6), np.float32)
    lyr = np.zeros((4, 4, 6), np.uint8)
    lyr[:, :, 1:3] = 3                # inside ILM..OPL (codes 2..8)
    lyr[:, :, 4:] = 12                # deeper layer, must be ignored
    octa[:, :, 2] = 0.5
    octa[:, :, 5] = 9.0               # bright but outside the slab
    lyr[0, 0, :] = 0                  # one column with no slab at all -> 0
    proj = arias.max_projection(octa, lyr, rows_per_chunk=3)
    assert proj[1, 1] == pytest.approx(0.5)
    assert proj[0, 0] == 0


def test_skeleton_length_counts_diagonals():
    s = np.zeros((10, 10), bool)
    s[2, 1:8] = True                  # 7 pixels in a row -> length 6
    assert arias.skeleton_length_px(s) == pytest.approx(6)
    d = np.eye(5, dtype=bool)         # 5 diagonal pixels -> 4 * sqrt(2)
    assert arias.skeleton_length_px(d) == pytest.approx(4 * math.sqrt(2))


def test_vessel_metrics_on_a_bar_are_in_mm():
    mask = np.zeros((100, 100), np.uint8)
    mask[48:52, 10:90] = 1            # 4 px wide (60 um), 80 px long (1.2 mm)
    m = arias.vessel_metrics(mask, um_per_px=15)
    assert m["vessel_fraction"] == pytest.approx(320 / 10000)
    assert m["field_area_mm2"] == pytest.approx(1.5 * 1.5)
    assert m["vessel_length_mm"] == pytest.approx(1.2, rel=0.1)
    assert m["mean_caliber_um"] == pytest.approx(60, rel=0.15)


def test_laterality_normalisation():
    assert arias._norm_eye("OD") == "R" and arias._norm_eye(b"os ") == "L"
    assert arias._norm_eye(np.array(["Left"])) == "L"
    assert arias._norm_eye("unknown") is None and arias._norm_eye(3) is None
    # Heidelberg ScanPosition as exported: (4, 1) uint16 character codes
    codes = np.array([[ord("O")], [ord("S")], [0], [0]], np.uint16)
    assert arias._norm_eye(codes) == "L"


def test_pixel_size_from_header():
    assert arias.pixel_size_um({"scale_x_um": 11.5, "bscan_spacing_um": 11.6})[1] == "header"
    um, src = arias.pixel_size_um({"scale_x_um": 11.5, "bscan_spacing_um": 23.0})
    assert um == arias.SRC_UM_PER_PX and "not square" in src
    assert arias.pixel_size_um({})[1].startswith("default")


def test_icc_perfect_and_random():
    from arias_sanity import icc_1_1
    a = np.arange(10, dtype=float)
    assert icc_1_1(a, a) == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    assert abs(icc_1_1(rng.normal(size=500), rng.normal(size=500))) < 0.15


def test_3mm_rescale_fits_6mm_canvas():
    img = np.full((304, 304), 200, np.uint8)
    mask = np.zeros((304, 304), np.uint8)
    mask[100:110, :] = 255            # 10 px band at 9.87 um -> about 6.6 px at 15 um
    img_c, mask_c = rescale_pair(img, mask, OCTA500_3MM_UM_PER_PX)
    assert img_c.shape == mask_c.shape == (400, 400)
    rows = np.where(img_c[:, 200] > 0)[0]
    assert len(rows) == 200           # 304 * 9.87 / 15 = 200 px of real image
    assert set(np.unique(mask_c)) <= {0, 255}
    assert 5 <= (mask_c[:, 200] > 0).sum() <= 8


def test_arias_outputs_are_gitignored():
    """Everything the ARIAS scripts write per scan lives under private/ (gitignored)."""
    from paths import ARIAS_OUT_ROOT
    probe = Path(ARIAS_OUT_ROOT) / "tag" / "mask" / "101-0000_L.png"
    r = subprocess.run(["git", "check-ignore", "-q", str(probe.relative_to(REPO))], cwd=REPO)
    assert r.returncode == 0, f"{probe} would be committed by git add -A"


def test_reliability_smoke():
    """Quality-driven L/R noise must be removed by the quality adjustment."""
    import arias_reliability
    arias_reliability.smoke()


def test_groups_smoke():
    """Subject-level OLS recovers a built-in MCI difference on synthetic data."""
    import arias_groups
    arias_groups.smoke()
