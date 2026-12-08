"""Fresh detection on the calibration images + unique-assignment plate
residuals for each candidate calibration, and GT-2D vs measured-centroid
closeness on frame 10000. Decides which .ori set is closer to the true
(simulator) cameras.

Run: ../openptv2/.venv/bin/python benchmark/calibration_fresh.py
"""
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from skimage import io, measure

from calibration_eval import CANDIDATES, ROOT, load_plate, make_cpar, project

from openptv2.calibration import Calibration


def detect_dots(img, th=12):
    mask = img > th
    lab = measure.label(mask)
    pts = []
    for r in measure.regionprops(lab, intensity_image=img):
        if r.area < 3 or r.area > 400:
            continue
        y, x = r.centroid_weighted
        pts.append((x, y))
    return np.array(pts)


def plate_residuals(cals, cpar, dets):
    ids, plate = load_plate()
    out = []
    for ci in range(3):
        proj = project(cals[ci], cpar, plate)
        D = np.linalg.norm(proj[:, None, :] - dets[ci][None, :, :], axis=2)
        ri, cj = linear_sum_assignment(D)
        d = D[ri, cj]
        ok = d < 5.0
        out.append((int(ok.sum()), float(np.sqrt(np.mean(d[ok] ** 2))), float(d[ok].max())))
        missing = [int(ids[i]) for i in ri[~ok]]
        if missing:
            print(f"  cam{ci+1} unmatched plate points: {missing}")
    return out


if __name__ == "__main__":
    dets = []
    for cam in (1, 2, 3):
        img = io.imread(ROOT / f"cal/cam{cam}.tif")
        d = detect_dots(img)
        dets.append(d)
        legacy = np.loadtxt(ROOT / f"cal/cam{cam}.tif0256_targets", skiprows=1)[:, 1:3]
        dist, _ = cKDTree(legacy).query(d)
        print(f"cam{cam}: fresh={len(d)} legacy={len(legacy)} "
              f"fresh->legacy NN median={np.median(dist):.3f}px max={dist.max():.3f}px")
    cpar = make_cpar()
    for name, files in CANDIDATES.items():
        cals = []
        for i, ori in enumerate(files):
            c = Calibration()
            c.from_file(str(ori), str(ROOT / f"cal/cam{i+1}.tif.addpar"))
            cals.append(c)
        print(f"\n{name}:")
        for ci, (n, rms, mx) in enumerate(plate_residuals(cals, cpar, dets)):
            print(f"  cam{ci+1}: matched {n}/27 rms={rms:.3f}px max={mx:.3f}px")

    # GT 2D vs measured centroids, frame 10000 (img/cam*.10000_targets are legacy detections)
    gt = np.loadtxt(ROOT / "ptc/ptc000.dat")
    print("\nGT frame0 2D vs legacy img targets (NN distance):")
    for ci, camname in enumerate(("cam1", "cam2", "cam3")):
        xy = gt[:, 4 + 2 * ci:6 + 2 * ci]
        seen = (xy[:, 0] != 0) | (xy[:, 1] != 0)
        det = np.loadtxt(ROOT / f"img/{camname}.10000_targets", skiprows=1)[:, 1:3]
        dist, _ = cKDTree(det).query(xy[seen])
        print(f"  {camname}: n={seen.sum()} median={np.median(dist):.3f}px "
              f"p90={np.percentile(dist,90):.3f}px frac<0.5px={(dist<0.5).mean():.3f}")
