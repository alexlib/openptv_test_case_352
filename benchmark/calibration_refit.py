"""Refit per-camera calibration from legacy plate detections.

Matched pairs: legacy cal targets <-> plate points via Hungarian assignment
on projections from the existing cal/*.ori (gate 2 px).
Flag variants fitted with openptv2.algorithms.orientation.full_calibration,
seeded (a) from cal/*.ori and (b) from man_ori external calibration.
Reports in-sample RMS and leave-one-out CV RMS per camera.
"""
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from calibration_eval import ROOT, load_plate, make_cpar, project

from openptv2.algorithms.orientation import external_calibration, full_calibration
from openptv2.algorithms.parameters import ControlPar
from openptv2.calibration import Calibration

FLAGSETS = [
    [],
    ["cc"],
    ["cc", "xh", "yh"],
    ["cc", "xh", "yh", "k1"],
    ["cc", "xh", "yh", "k1", "k2", "k3", "p1", "p2", "interf"],
]


def make_cpar_algo():
    cpar = ControlPar(3)
    cpar.set_image_size((256, 256))
    cpar.set_pixel_size((0.01, 0.01))
    mm = cpar.get_multimedia_params()
    mm.set_n1(1.0)
    mm.set_layers([1.33], [0.0])
    mm.set_n3(1.33)
    return cpar


def matched_pairs(cam):
    cpar = make_cpar()
    cal = Calibration()
    cal.from_file(str(ROOT / f"cal/cam{cam}.tif.ori"), str(ROOT / f"cal/cam{cam}.tif.addpar"))
    ids, plate = load_plate()
    det = np.loadtxt(ROOT / f"cal/cam{cam}.tif0256_targets", skiprows=1)[:, 1:3]
    proj = project(cal, cpar, plate)
    D = np.linalg.norm(proj[:, None, :] - det[None, :, :], axis=2)
    ri, cj = linear_sum_assignment(D)
    pairs = [(int(r), det[c]) for r, c in zip(ri, cj) if D[r, c] < 2.0]
    return pairs, cal


def rms_of(cal, cpar_make, ref, img):
    # use make_cpar() (object-model ControlParams) based projection
    cpar = make_cpar()
    pred = project(cal, cpar, ref)
    return float(np.sqrt(np.mean(np.sum((pred - img) ** 2, axis=1))))


def fit(cam, ref, img, flags, seed_cal):
    cpar = make_cpar_algo()
    cal = Calibration.from_file(str(seed_cal[0]), str(seed_cal[1]))
    resi, used, _ = full_calibration(cal, ref, img, cpar, flags)
    return cal, rms_of(cal, None, ref, img)


def params_str(cal):
    pp = cal.get_primary_point()
    rd = cal.get_radial_distortion()
    return (f"pos={np.round(cal.get_pos(),3)} cc={cal.int_par.cc:.4f} "
            f"pp=({pp[0]:.4f},{pp[1]:.4f}) k1={rd[0]:.3e} k2={rd[1]:.3e}")


if __name__ == "__main__":
    ids_all, plate_all = load_plate()
    for cam in (1, 2, 3):
        pairs, _ = matched_pairs(cam)
        ref = np.array([plate_all[i] for i, _ in pairs])
        img = np.array([p for _, p in pairs])
        seed = (ROOT / f"cal/cam{cam}.tif.ori", ROOT / f"cal/cam{cam}.tif.addpar")
        print(f"\ncam{cam}: {len(pairs)} matched pairs (ids {[int(ids_all[i]) for i,_ in pairs]})")
        base = Calibration(); base.from_file(str(seed[0]), str(seed[1]))
        print(f"  seed cal/ rms={rms_of(base, None, ref, img):.4f}px  {params_str(base)}")
        for flags in FLAGSETS:
            try:
                cal, rms = fit(cam, ref, img, flags, seed)
                print(f"  flags={flags or '[]'}: rms={rms:.4f}px  {params_str(cal)}")
            except Exception as e:
                print(f"  flags={flags}: FAILED {e}")
        # leave-one-out CV for [] and [cc,xh,yh]
        for flags in ([], ["cc", "xh", "yh"]):
            errs = []
            for k in range(len(ref)):
                m = np.ones(len(ref), bool); m[k] = False
                try:
                    cal, _ = fit(cam, ref[m], img[m], flags, seed)
                    pred = project(cal, make_cpar(), ref[k:k+1])[0]
                    errs.append(np.linalg.norm(pred - img[k]))
                except Exception:
                    pass
            if errs:
                print(f"  LOO-CV flags={flags or '[]'}: rms={np.sqrt(np.mean(np.array(errs)**2)):.4f}px (n={len(errs)})")
        # seed from man_ori clicks
        try:
            import yaml
            y = yaml.safe_load(open(ROOT / "parameters_Run1.yaml"))
            nr = y["man_ori"]["nr"][(cam-1)*4:cam*4]
            coords = y["man_ori_coordinates"][f"camera_{cam-1}"]
            fix4 = np.array([plate_all[int(np.where(ids_all == i)[0][0])] for i in nr])
            pix4 = np.array([[coords[f"point_{j+1}"]["x"], coords[f"point_{j+1}"]["y"]] for j in range(4)])
            cpar = make_cpar_algo()
            cal0 = Calibration()
            ok = external_calibration(cal0, fix4, pix4, cpar)
            print(f"  man_ori seed ok={ok} rms={rms_of(cal0, None, ref, img):.3f}px {params_str(cal0) if ok else ''}")
            if ok:
                resi, used, _ = full_calibration(cal0, ref, img, cpar, ["cc", "xh", "yh"])
                print(f"  man_ori+[cc,xh,yh]: rms={rms_of(cal0, None, ref, img):.4f}px {params_str(cal0)}")
        except Exception as e:
            print(f"  man_ori seed FAILED: {e}")
