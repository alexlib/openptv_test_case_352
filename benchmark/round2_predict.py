"""Prediction-assisted recovery (STB-style shake step), one round.

For every round-1 track (trajectories table of res/run.zarr), predict the
particle position in frames where the track is missing (interior gaps by
interpolation, plus one-frame extensions at both ends by velocity
extrapolation). Search the *leftover* detections (not used by any round-1
correspondence) near the projected prediction in each camera; accept a
triangulation from >=2 cameras if reprojection RMS and distance to the
prediction pass gates. Accepted points are merged into the round-1
correspondences and the merged store is re-tracked; scored vs R1/R2.

Run: ../openptv2/.venv/bin/python benchmark/round2_predict.py
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
from calibration_eval import project  # noqa: E402
from common import ROOT, load_cals, make_cpar  # noqa: E402
from run_variant import get_r2, score_store  # noqa: E402

from openptv2.storage import RunStore  # noqa: E402

VENV = ROOT.parent / "openptv2" / ".venv" / "bin"
SRC = ROOT / "res" / "run.zarr"
FRAMES = list(range(10000, 10145))
GATE_PX = 2.5
MAX_RMS_PX = 0.6
MAX_PRED_DIST = 0.30  # mm


def leftover_detections():
    """per frame/cam: (xy array, full-row indices) of detections not used in round 1."""
    s = RunStore(SRC, mode="r")
    out = {}
    for f in FRAMES:
        _pos, ids = s.read_correspondences(f)
        per = []
        for cam in range(3):
            full = np.asarray(s.root[f"targets/cam_{cam}/frame_{f:06d}"])
            used = set(ids[:, cam][ids[:, cam] >= 0].tolist())
            keep = np.array([i for i in range(len(full)) if i not in used])
            per.append((full[keep][:, 1:3], keep))
        out[f] = per
    return out, s


def round1_tracks(s):
    t = s.root["trajectories"]
    tid = np.asarray(t["trajid"][:])
    tt = np.asarray(t["time"][:])
    tp = np.asarray(t["pos"][:]) * 1000.0
    tracks = []
    for id_ in np.unique(tid):
        sel = np.where(tid == id_)[0]
        order = sel[np.argsort(tt[sel])]
        tracks.append((tt[order].astype(int), tp[order]))
    return tracks


def triangulate_subset(cals, cpar, obs, x0):
    def resid(x):
        return np.concatenate(
            [project(cals[ci], cpar, x[None, :])[0] - xy for ci, xy in obs])

    sol = least_squares(resid, x0, xtol=1e-12, ftol=1e-12)
    r = resid(sol.x)
    return sol.x, float(np.sqrt(np.mean(r**2)))


def recover(left, tracks, cals, cpar, interior_only=False):
    """Returns dict frame -> list of (pos, cam_ids_full, pred_dist, rms)."""
    candidates = []  # (pred_dist, frame, pos, {cam: det_local_idx}, rms)
    for times, pos in tracks:
        tset = {int(t): k for k, t in enumerate(times)}
        # frames to try: interior gaps (+ one extension at each end unless interior_only)
        try_frames = []
        f0, f1 = int(times[0]), int(times[-1])
        lo = f0 if interior_only else f0 - 1
        hi = f1 if interior_only else f1 + 1
        for f in range(lo, hi + 1):
            if f in tset or f < 10000 or f > 10144:
                continue
            try_frames.append(f)
        for f in try_frames:
            if f < f0:  # backward extrapolation
                vel = pos[1] - pos[0]
                pred = pos[0] + vel * (f - f0)
            elif f > f1:  # forward extrapolation
                vel = pos[-1] - pos[-2]
                pred = pos[-1] + vel * (f - f1)
            else:  # interior gap: linear interpolation between bracketing points
                j = np.searchsorted(times, f)
                ta, tb = times[j - 1], times[j]
                w = (f - ta) / (tb - ta)
                pred = pos[j - 1] * (1 - w) + pos[j] * w
            obs = []
            det_idx = {}
            for cam in range(3):
                xy_left, keep = left[f][cam]
                if len(xy_left) == 0:
                    continue
                proj = project(cals[cam], cpar, pred[None, :])[0]
                d, j = cKDTree(xy_left).query(proj[None, :])
                if d[0] < GATE_PX:
                    obs.append((cam, xy_left[j[0]]))
                    det_idx[cam] = (int(j[0]), int(keep[j[0]]))
            if len(obs) < 2:
                continue
            xyz, rms = triangulate_subset(cals, cpar, obs, pred)
            pdist = float(np.linalg.norm(xyz - pred))
            if rms < MAX_RMS_PX and pdist < MAX_PRED_DIST:
                candidates.append((pdist, f, xyz, det_idx, rms))
    # greedy claim: each leftover detection used at most once
    candidates.sort(key=lambda c: c[0])
    claimed = set()
    accepted = {}
    for pdist, f, xyz, det_idx, rms in candidates:
        keys = {(cam, f, loc) for cam, (loc, _full) in det_idx.items()}
        if keys & claimed:
            continue
        claimed |= keys
        cam_ids = np.full(4, -1, int)
        for cam, (_loc, full) in det_idx.items():
            cam_ids[cam] = full
        accepted.setdefault(f, []).append((xyz, cam_ids, pdist, rms))
    return accepted


def main():
    global GATE_PX, MAX_RMS_PX, MAX_PRED_DIST
    interior_only = len(sys.argv) > 1 and sys.argv[1] == "interior"
    if len(sys.argv) > 2:
        MAX_PRED_DIST = float(sys.argv[2])
    if len(sys.argv) > 3:
        MAX_RMS_PX = float(sys.argv[3])
    tag = "r2_predict_interior" if interior_only else "r2_predict_merged"
    cals = load_cals("cal")
    cpar = make_cpar()
    left, s = leftover_detections()
    tracks = round1_tracks(s)
    acc = recover(left, tracks, cals, cpar, interior_only=interior_only)
    n_rec = sum(len(v) for v in acc.values())
    ncam = {2: 0, 3: 0}
    for v in acc.values():
        for _xyz, ids, _pd, _rms in v:
            ncam[int((ids[:3] >= 0).sum())] += 1
    print(f"recovered points: {n_rec} (2cam={ncam[2]}, 3cam={ncam[3]})")
    # score recovered points alone vs R2 FN set
    r2 = get_r2()
    from common import match_points
    tp_new = fp_new = 0
    for f, items in acc.items():
        fi = f - 10000
        ref = r2["xyz"][fi]
        pos1, _ = s.read_correspondences(f)
        _t, _fp, _fn, _e, _pi, ri1 = match_points(pos1, ref, 0.5)
        missed = set(np.setdiff1d(np.arange(len(ref)), ri1).tolist())
        pts = np.array([it[0] for it in items])
        _t, _fp, _fn, _e, _pi2, ri2 = match_points(pts, ref, 0.5)
        tp_new += int(sum(1 for r in ri2 if int(r) in missed))
        fp_new += int(len(pts) - sum(1 for r in ri2 if int(r) in missed))
    print(f"recovered TP (round1 FN): {tp_new}, new FP: {fp_new}, still FN: {818 - tp_new}")
    # merge into a new store + retrack
    farm = ROOT / "benchmark" / "runs" / tag
    farm.mkdir(parents=True, exist_ok=True)
    import shutil
    (farm / "res").mkdir(exist_ok=True)
    store_path = farm / "res" / "run.zarr"
    if store_path.exists():
        shutil.rmtree(store_path)
    dst = RunStore(store_path, mode="w")
    for f in FRAMES:
        for cam in range(3):
            dst.write_targets(cam, f, np.asarray(s.root[f"targets/cam_{cam}/frame_{f:06d}"]))
        pos1, ids1 = s.read_correspondences(f)
        if f in acc:
            pos2 = np.array([it[0] for it in acc[f]])
            ids2 = np.array([it[1] for it in acc[f]])
            pos = np.vstack([pos1, pos2])
            ids = np.vstack([ids1, ids2])
        else:
            pos, ids = pos1, ids1
        dst.write_correspondences(f, pos, ids)
    for link, target in (("img", ROOT / "img"), ("cal", ROOT / "cal")):
        p = farm / link
        if p.is_symlink():
            p.unlink()
        elif not p.exists():
            p.symlink_to(target)
    import yaml
    y = yaml.safe_load(open(ROOT / "parameters_Run1.yaml"))
    y["output"] = {"store": "res/run.zarr"}
    ypath = farm / "parameters_Run1.yaml"
    with open(ypath, "w") as fh:
        yaml.safe_dump(y, fh, default_flow_style=False, sort_keys=False)
    cmd = [str(VENV / "openptv2-batch"), str(ypath), "10000", "10144", "--mode", "tracking"]
    print("RUN:", " ".join(cmd))
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=farm)
    print("\n".join((p.stdout + p.stderr).splitlines()[-4:]))
    if p.returncode != 0:
        raise RuntimeError("tracking failed")
    res = score_store(store_path, 10000, 10144)
    out = dict(variant=tag, cal="cal",
               overrides={"round2": f"prediction-assisted recovery interior_only={interior_only} maxdist={MAX_PRED_DIST} maxrms={MAX_RMS_PX}"},
               first=10000, last=10144, **res)
    print(json.dumps(out, indent=1))
    with open(ROOT / "benchmark" / "results" / "variants.jsonl", "a") as fh:
        fh.write(json.dumps(out) + "\n")
    with open(ROOT / "benchmark" / "results" / f"{tag}.json", "w") as fh:
        json.dump(dict(ncam=ncam, tp_new=tp_new, fp_new=fp_new, merged=res), fh, indent=1)


if __name__ == "__main__":
    main()
