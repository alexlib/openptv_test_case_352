"""Evaluate candidate calibration (.ori) sets for case 352.

Metrics per candidate set:
  A) plate reprojection: project the 27 known plate points (cal/target_file.txt),
     match to the legacy detected targets on the calibration images, report
     matched count / RMS / max error in px.
  B) plate triangulation: triangulate matched plate points from all cameras
     (least-squares on reprojection error) and compare to nominal positions [mm].
  C) GT reprojection: project every GT particle (ptc/*.dat, xyz in mm) and
     compare with the GT 2D coordinates per camera [px].

Run with the openptv2 venv python from the repo root:
    ../openptv2/.venv/bin/python benchmark/calibration_eval.py
"""
import glob
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from openptv2.calibration import Calibration
from openptv2.imgcoord import image_coordinates
from openptv2.parameters import ControlParams
from openptv2.transforms import convert_arr_metric_to_pixel

ROOT = Path(__file__).resolve().parent.parent

CANDIDATES = {
    "cal": [ROOT / f"cal/cam{i}.tif.ori" for i in (1, 2, 3)],
    "cal_with_central_points": [
        ROOT / f"cal_with_central_points/cam{i}.tif.ori" for i in (1, 2, 3)
    ],
    "cal_bck": [ROOT / f"cal/cam{i}.tif.ori.bck" for i in (1, 2, 3)],
}
ADDPAR = [ROOT / f"cal/cam{i}.tif.addpar" for i in (1, 2, 3)]


def make_cpar():
    cpar = ControlParams(3)
    cpar.set_image_size((256, 256))
    cpar.set_pixel_size((0.01, 0.01))
    mm = cpar.get_multimedia_params()
    mm.set_n1(1.0)
    mm.set_layers([1.33], [0.0])
    mm.set_n3(1.33)
    return cpar


def project(cal, cpar, xyz_mm):
    """XYZ [mm] -> pixel coords for one camera."""
    metric = image_coordinates(np.asarray(xyz_mm, float), cal, cpar.get_multimedia_params())
    return convert_arr_metric_to_pixel(metric, cpar)


def load_plate():
    d = np.loadtxt(ROOT / "cal/target_file.txt")
    return d[:, 0].astype(int), d[:, 1:4]


def load_legacy_cal_targets(cam):
    """cal/cam{i}.tif0256_targets -> (n,2) pixel coords."""
    d = np.loadtxt(ROOT / f"cal/cam{cam}.tif0256_targets", skiprows=1)
    return d[:, 1:3]


def triangulate(cals, cpar, obs):
    """obs: list of (cam_idx, xy_px). Least squares on reprojection error."""
    x0 = np.zeros(3)
    # crude init: nominal-ish centroid via linear rays is overkill; start at origin
    # (volume is +-10 mm, projection is smooth) - better: use first-cam ray back-project
    # fallback: least_squares from multiple starts
    def resid(x):
        r = []
        for ci, xy in obs:
            r.append(project(cals[ci], cpar, x[None, :])[0] - xy)
        return np.concatenate(r)

    best = None
    for start in (np.zeros(3), np.array([0.0, 0.0, 0.0])):
        sol = least_squares(resid, start, xtol=1e-12, ftol=1e-12)
        if best is None or sol.cost < best.cost:
            best = sol
    return best.x, float(resid(best.x) @ resid(best.x))


def eval_candidate(name, ori_files):
    cpar = make_cpar()
    cals = []
    for ori, add in zip(ori_files, ADDPAR):
        c = Calibration()
        c.from_file(str(ori), str(add))
        cals.append(c)
    ids, plate = load_plate()
    print(f"\n=== {name} ===")
    matched = {}  # plate idx -> list[(cam, xy)]
    for ci in range(3):
        proj = project(cals[ci], cpar, plate)
        det = load_legacy_cal_targets(ci + 1)
        tree = cKDTree(det)
        dist, idx = tree.query(proj)
        ok = dist < 5.0
        rms = float(np.sqrt(np.mean(dist[ok] ** 2))) if ok.any() else float("nan")
        print(
            f" cam{ci+1}: matched {ok.sum()}/27  rms={rms:.3f}px  max={dist[ok].max():.3f}px"
            f"  (detected={len(det)})"
        )
        for pi in np.where(ok)[0]:
            matched.setdefault(int(pi), []).append((ci, det[idx[pi]]))
    # triangulation vs nominal
    errs = []
    for pi, obs in sorted(matched.items()):
        if len(obs) >= 2:
            xyz, _ = triangulate(cals, cpar, obs)
            errs.append(np.linalg.norm(xyz - plate[pi]))
    errs = np.array(errs)
    if len(errs):
        print(
            f" triangulated {len(errs)} plate pts: err rms={np.sqrt(np.mean(errs**2)):.4f}mm"
            f" median={np.median(errs):.4f}mm max={errs.max():.4f}mm"
        )
    # GT reprojection
    gt_files = sorted(glob.glob(str(ROOT / "ptc/ptc*.dat")))
    res = [[] for _ in range(3)]
    for f in gt_files:
        d = np.loadtxt(f)
        xyz = d[:, 1:4] * 10.0
        for ci in range(3):
            xy_gt = d[:, 4 + 2 * ci:6 + 2 * ci]
            seen = (xy_gt[:, 0] != 0) | (xy_gt[:, 1] != 0)
            if not seen.any():
                continue
            pred = project(cals[ci], cpar, xyz[seen])
            res[ci].append(np.linalg.norm(pred - xy_gt[seen], axis=1))
    allr = []
    for ci in range(3):
        r = np.concatenate(res[ci])
        allr.append(r)
        print(
            f" GT cam{ci+1}: n={len(r)} rms={np.sqrt(np.mean(r**2)):.3f}px"
            f" median={np.median(r):.3f}px p95={np.percentile(r,95):.3f}px"
        )
    r = np.concatenate(allr)
    print(f" GT all: rms={np.sqrt(np.mean(r**2)):.3f}px median={np.median(r):.3f}px")
    return cals


if __name__ == "__main__":
    for name, files in CANDIDATES.items():
        eval_candidate(name, files)
