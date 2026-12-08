"""Shared helpers: GT loading, re-triangulated reference, point matching.

References:
  R1 = ptc/*.dat as given (3D triangulated by the original software with the
       cal_with_central_points calibration; carries a constant -0.434 mm
       z-offset vs the plate-calibrated frame).
  R2 = GT 2D measurements re-triangulated with the best (plate) calibration.
       Particles whose 2D measurements are internally inconsistent
       (reprojection RMS > 1 px under the best calibration) are dropped.
"""
import glob
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent


def load_gt():
    """-> list of dicts per frame: xyz [mm], xy2d [n,3,2] px, intensity."""
    frames = []
    for f in sorted(glob.glob(str(ROOT / "ptc" / "ptc*.dat"))):
        d = np.loadtxt(f)
        frames.append(
            dict(
                xyz=d[:, 1:4] * 10.0,
                xy2d=d[:, 4:10].reshape(-1, 3, 2),
                intensity=d[:, 10],
            )
        )
    return frames


def load_cals(name):
    from openptv2.calibration import Calibration

    sub = {"cal": "cal", "central": "cal_with_central_points"}[name]
    return [
        Calibration.from_file(str(ROOT / sub / f"cam{i}.tif.ori"),
                              str(ROOT / sub / f"cam{i}.tif.addpar"))
        for i in (1, 2, 3)
    ]


def make_cpar():
    from openptv2.parameters import ControlParams

    cpar = ControlParams(3)
    cpar.set_image_size((256, 256))
    cpar.set_pixel_size((0.01, 0.01))
    mm = cpar.get_multimedia_params()
    mm.set_n1(1.0)
    mm.set_layers([1.33], [0.0])
    mm.set_n3(1.33)
    return cpar


def triangulate(cals, cpar, xy2d, x0):
    """xy2d: [3,2] (one particle, all cams). Returns xyz, reproj rms px."""
    from calibration_eval import project

    def resid(x):
        return np.concatenate(
            [project(cals[ci], cpar, x[None, :])[0] - xy2d[ci] for ci in range(3)]
        )

    sol = least_squares(resid, x0, xtol=1e-12, ftol=1e-12)
    r = resid(sol.x)
    return sol.x, float(np.sqrt(np.mean(r**2)))


def build_r2(cals_name="cal", rms_max=1.0):
    """Re-triangulated GT reference. Returns list of xyz arrays (filtered)
    aligned with load_gt() frames, plus per-frame keep masks."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    cals = load_cals(cals_name)
    cpar = make_cpar()
    frames = load_gt()
    out, masks, rmss = [], [], []
    for fr in frames:
        keep_xyz, keep = [], []
        fr_rms = []
        for k in range(len(fr["xyz"])):
            xyz, rms = triangulate(cals, cpar, fr["xy2d"][k], fr["xyz"][k])
            fr_rms.append(rms)
            keep.append(rms <= rms_max)
            keep_xyz.append(xyz)
        keep = np.array(keep)
        out.append(np.array(keep_xyz)[keep])
        masks.append(keep)
        rmss.append(np.array(fr_rms))
    return out, masks, rmss


def match_points(pred, ref, tol=0.5):
    """Greedy NN matching pred->ref within tol [mm].
    Returns (tp, fp, fn, errors_mm array, pred_idx, ref_idx)."""
    if len(ref) == 0 or len(pred) == 0:
        return 0, len(pred), len(ref), np.array([]), np.array([], int), np.array([], int)
    ok_rows = np.isfinite(pred).all(axis=1)
    if not ok_rows.all():
        keep = np.where(ok_rows)[0]
        tp, _fp, _fn, errs, pi, ri = match_points(pred[keep], ref, tol)
        return tp, len(pred) - tp, len(ref) - tp, errs, keep[pi] if len(pi) else pi, ri
    d, j = cKDTree(ref).query(pred)
    ok = d < tol
    # enforce uniqueness greedily by ascending distance
    order = np.argsort(d)
    used_ref, pi_, ri_, errs = set(), [], [], []
    for i in order:
        if not ok[i] or j[i] in used_ref:
            continue
        used_ref.add(j[i])
        pi_.append(i); ri_.append(j[i]); errs.append(d[i])
    tp = len(pi_)
    return tp, len(pred) - tp, len(ref) - tp, np.array(errs), np.array(pi_), np.array(ri_)
