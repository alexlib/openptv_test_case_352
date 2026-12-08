"""Error-budget analysis for the best variant (v16) + legacy baseline scoring.

Outputs benchmark/results/analysis.json with:
  - FN attribution (detection missing per cam vs correspondence rejected)
  - FP decomposition (dropped-GT reconstructions, ghosts est. from control)
  - points P/R vs min trajectory length (operating curve)
  - position-error percentiles of true positives vs R2
  - legacy res/ptv_is.* points scored vs R1 and R2
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, load_gt, match_points  # noqa: E402
from run_variant import get_r2  # noqa: E402

from openptv2.storage import RunStore  # noqa: E402

STORE = ROOT / "benchmark" / "runs" / "v16_gvth3_eps0005" / "res" / "run.zarr"


def main():
    out = {}
    r2 = get_r2()
    r2_xyz, masks = r2["xyz"], r2["masks"]
    gt = load_gt()
    s = RunStore(STORE, mode="r")
    fn_cat = Counter()
    fn_total = 0
    fp_dropped = 0
    fp_total = 0
    tp_errs = []
    # trajectory lengths
    traj = s.root["trajectories"]
    tid = np.asarray(traj["trajid"][:])
    tt = np.asarray(traj["time"][:])
    tp_pos = np.asarray(traj["pos"][:]) * 1000.0
    lens = Counter(tid.tolist())
    curve = {}
    for L in (1, 2, 3, 5, 8, 10, 15, 20, 30):
        curve[L] = [0, 0]  # tp, fp within tracks len>=L (traj rows only)
    for fi in range(145):
        f = 10000 + fi
        pos, _ids = s.read_correspondences(f)
        _t, _fp, _fn, errs, pi, ri = match_points(pos, r2_xyz[fi], 0.5)
        tp_errs.append(errs)
        matched_ref = set(ri.tolist())
        # targets from store for FN attribution
        det_by_cam = []
        for ci in range(3):
            key = f"targets/cam_{ci}/frame_{f:06d}"
            arr = np.asarray(s.root[key]) if key in s.root else np.empty((0, 8))
            det_by_cam.append(arr[:, 1:3] if len(arr) else arr)  # cols: id, x, y, ...
        # map R2 index -> original GT row index (masks)
        gt_rows = np.where(masks[fi])[0]
        for k in range(len(r2_xyz[fi])):
            if k in matched_ref:
                continue
            fn_total += 1
            grow = gt_rows[k]
            ndet = 0
            for ci in range(3):
                xy = gt[fi]["xy2d"][grow, ci]
                if len(det_by_cam[ci]):
                    d, _ = cKDTree(det_by_cam[ci]).query(xy[None, :])
                    if d[0] < 1.0:
                        ndet += 1
            fn_cat[f"detected_in_{ndet}_cams"] += 1
        # FP decomposition
        matched_pred = set(pi.tolist())
        fps = [pos[k] for k in range(len(pos)) if k not in matched_pred]
        fp_total += len(fps)
        dmask = ~masks[fi]
        if dmask.any() and fps:
            cand = gt[fi]["xyz"][dmask].copy()
            cand[:, 2] -= 0.4339
            d, _ = cKDTree(cand).query(np.array(fps))
            fp_dropped += int((d < 0.5).sum())
        # track-length curve (trajectory rows only)
        sel = np.where(tt == f)[0]
        if len(sel):
            _t2, _f2, _n2, _e2, pj, _rj = match_points(tp_pos[sel], r2_xyz[fi], 0.5)
            mps = {int(sel[i]) for i in pj.tolist()}
            for row in sel:
                L = lens[tid[row]]
                is_tp = row in mps
                for thr in curve:
                    if L >= thr:
                        curve[thr][0 if is_tp else 1] += 1
    tp_errs = np.concatenate([e for e in tp_errs if len(e)])
    out["fn_total"] = int(fn_total)
    out["fn_by_detection_cams"] = dict(fn_cat)
    out["fp_total"] = int(fp_total)
    out["fp_explained_by_dropped_gt"] = int(fp_dropped)
    out["tp_error_mm"] = dict(
        median=float(np.median(tp_errs)),
        p90=float(np.percentile(tp_errs, 90)),
        p99=float(np.percentile(tp_errs, 99)),
        rms=float(np.sqrt(np.mean(tp_errs**2))),
    )
    total_r2 = int(sum(len(x) for x in r2_xyz))
    out["tracklen_curve"] = {}
    for L, (tp_, fp_) in sorted(curve.items()):
        out["tracklen_curve"][str(L)] = dict(
            tp=int(tp_), fp=int(fp_),
            prec=tp_ / max(tp_ + fp_, 1),
            rec=tp_ / total_r2,
        )
    # legacy res/ptv_is scoring (points only)
    for ref_name, ref_list in (("R1", [g["xyz"] for g in gt]), ("R2", r2_xyz)):
        TP = FP = FN = 0
        errs = []
        for fi in range(145):
            f = 10000 + fi
            try:
                d = np.loadtxt(ROOT / f"res/ptv_is.{f}", skiprows=1)
            except Exception:
                continue
            if d.ndim == 1:
                d = d[None, :]
            xyz = d[:, 2:5] if d.shape[1] >= 5 else d[:, :3]
            # ptv_is columns: id, t, x, y, z ... (verify by scoring sanity below)
            tp, fp, fn, e, _pi, _ri = match_points(xyz, ref_list[fi], 0.5)
            TP += tp; FP += fp; FN += fn
            if len(e):
                errs.append(e)
        errs = np.concatenate(errs) if errs else np.array([])
        out[f"legacy_res_vs_{ref_name}"] = dict(
            prec=TP / max(TP + FP, 1), rec=TP / max(TP + FN, 1),
            f1=2 * TP / max(2 * TP + FP + FN, 1),
            rms=float(np.sqrt(np.mean(errs**2))) if len(errs) else None,
        )
    print(json.dumps(out, indent=1))
    with open(ROOT / "benchmark" / "results" / "analysis.json", "w") as fh:
        json.dump(out, fh, indent=1)
    return out


if __name__ == "__main__":
    main()
