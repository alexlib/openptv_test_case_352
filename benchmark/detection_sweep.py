"""Detection stage sweep vs GT 2D measurements.

Uses the pipeline's own detection path (preprocess_image + target_recognition)
with TargRecParams variants. Scoring per camera over all 145 frames:
  recall    = GT particles with a detection within tol px
  precision = detections matched to a GT particle within tol px
GT 2D = original-software centroids (match legacy *_targets to ~0.02 px).

Run: ../openptv2/.venv/bin/python benchmark/detection_sweep.py [nframes]
"""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from skimage import io

sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, load_gt  # noqa: E402

from openptv2.pipeline.ptv import _populate_tpar  # noqa: E402
from openptv2.image_processing import preprocess_image  # noqa: E402
from openptv2.parameters import ControlParams  # noqa: E402
from openptv2.segmentation import target_recognition  # noqa: E402

BASE = dict(gvthres=[10, 10, 10, -999], disco=50, nnmin=3, nnmax=100,
            nxmin=2, nxmax=20, nymin=2, nymax=20, sumg_min=100, cr_sz=8)

VARIANTS = {
    "legacy": {},
    "gvth5": dict(gvthres=[5, 5, 5, -999]),
    "gvth15": dict(gvthres=[15, 15, 15, -999]),
    "gvth20": dict(gvthres=[20, 20, 20, -999]),
    "gvth25": dict(gvthres=[25, 25, 25, -999]),
    "sumg50": dict(sumg_min=50),
    "sumg200": dict(sumg_min=200),
    "cr_sz2": dict(cr_sz=2),
    "cr_sz4": dict(cr_sz=4),
    "nnmax500": dict(nnmax=500),
    "disco200": dict(disco=200),
    "hp25+gvth10+sumg50": dict(sumg_min=50),
}


def make_cpar():
    cpar = ControlParams(3)
    cpar.set_image_size((256, 256))
    cpar.set_pixel_size((0.01, 0.01))
    mm = cpar.get_multimedia_params()
    mm.set_n1(1.0)
    mm.set_layers([1.33], [0.0])
    mm.set_n3(1.33)
    return cpar


def detect_frame(images, tpar, cpar):
    out = []
    for ci in range(3):
        hp = preprocess_image(images[ci], 0, cpar, 25)
        t = target_recognition(hp, tpar, ci, cpar)
        pts = np.array([[tt.x, tt.y] for tt in t]) if len(t) else np.empty((0, 2))
        out.append(pts)
    return out


def score(dets_per_frame, gt_frames, tol=1.0):
    tp = fp = fn = 0
    errs = []
    for dets, gt in zip(dets_per_frame, gt_frames):
        for ci in range(3):
            ref = gt["xy2d"][:, ci, :]
            det = dets[ci]
            if len(det) == 0:
                fn += len(ref)
                continue
            d, j = cKDTree(ref).query(det)
            ok = d < tol
            # unique ref assignment (greedy by distance)
            used = set(); matched = 0
            for i in np.argsort(d):
                if ok[i] and j[i] not in used:
                    used.add(j[i]); matched += 1; errs.append(d[i])
            tp += matched
            fp += len(det) - matched
            fn += len(ref) - matched
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return dict(tp=tp, fp=fp, fn=fn, prec=prec, rec=rec, f1=f1,
                err_med=float(np.median(errs)) if errs else float("nan"))


if __name__ == "__main__":
    nframes = int(sys.argv[1]) if len(sys.argv) > 1 else 145
    gt = load_gt()[:nframes]
    cpar = make_cpar()
    # preload images
    print(f"loading {nframes} frames x3 cams...")
    all_images = []
    for fi in range(nframes):
        fr = 10000 + fi
        all_images.append([io.imread(ROOT / f"img/cam{ci+1}.{fr}") for ci in range(3)])
    for name, over in VARIANTS.items():
        kw = {**BASE, **over}
        tpar = _populate_tpar({"targ_rec": kw}, 3)
        dets = [detect_frame(imgs, tpar, cpar) for imgs in all_images]
        s = score(dets, gt, tol=1.0)
        ndet = np.mean([sum(len(d) for d in dd) for dd in dets])
        print(f"{name:22s} det/fr={ndet:6.1f} TP={s['tp']:6d} FP={s['fp']:6d} FN={s['fn']:6d} "
              f"P={s['prec']:.3f} R={s['rec']:.3f} F1={s['f1']:.3f} err_med={s['err_med']:.3f}px")
