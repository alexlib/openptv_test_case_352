"""Round-2 with image subtraction (STB-style), one round.

1. For every round-1 accepted detection, fit a Gaussian (centroid from the
   detection, sigmas from patch second moments, amplitude by least-squares
   scale) and subtract it from the camera image.
2. Re-detect on the residual images (pipeline detection path) -> residual
   detections (merged-blob partners and stolen-detection particles become
   visible again).
3. Blind correspondence on residual detections (batch mode=match, eps0
   from argv).
4. Prediction shake for interior track gaps on the detections left over
   after (3), gates: >=2 cams, reproj RMS < 0.5 px, |triangulated -
   predicted| < 0.2 mm.
5. Merge round-1 + recovered correspondences (targets = round-1 targets
   followed by residual targets), re-track, score vs R1/R2.

Run: ../openptv2/.venv/bin/python benchmark/round2_image.py [eps0]
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml
import zarr
from skimage import io

sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, load_cals, make_cpar, match_points  # noqa: E402
from round2_predict import recover, round1_tracks  # noqa: E402
from run_variant import get_r2, score_store  # noqa: E402

from openptv2.image_processing import preprocess_image  # noqa: E402
from openptv2.pipeline.ptv import _populate_tpar  # noqa: E402
from openptv2.segmentation import target_recognition  # noqa: E402
from openptv2.storage import RunStore  # noqa: E402

VENV = ROOT.parent / "openptv2" / ".venv" / "bin"
SRC = ROOT / "res" / "run.zarr"
FRAMES = list(range(10000, 10145))
HALF = 7


def build_templates(src, n_frames=20):
    """Median aligned patches of isolated detections, per size class."""
    from scipy import ndimage
    from scipy.spatial import cKDTree

    pools = {"small": [], "med": [], "large": []}
    for f in range(10000, 10000 + n_frames):
        for cam in range(3):
            img = io.imread(ROOT / f"img/cam{cam+1}.{f}").astype(float)
            arr = np.asarray(src.root[f"targets/cam_{cam}/frame_{f:06d}"])
            xy = arr[:, 1:3]
            if len(xy) < 2:
                continue
            d, _ = cKDTree(xy).query(xy, k=2)
            for i in np.where(d[:, 1] > 12)[0]:
                x0, y0 = xy[i]
                xi, yi = int(round(x0)), int(round(y0))
                if xi - HALF < 0 or yi - HALF < 0 or xi + HALF >= 256 or yi + HALF >= 256:
                    continue
                p = img[yi - HALF:yi + HALF + 1, xi - HALF:xi + HALF + 1]
                p = ndimage.shift(p, (yi - y0, xi - x0), order=3, mode="constant")
                sz = arr[i, 4] + arr[i, 5]
                key = "small" if sz <= 7 else ("med" if sz <= 11 else "large")
                pools[key].append(p)
    return {k: np.median(np.stack(v), axis=0) for k, v in pools.items()}


def subtract_blobs(img, rows, templates):
    """Subtract amplitude-fitted empirical templates for target rows.
    rows: (N,8) target rows [pnr,x,y,n,nx,ny,sumg,tnr]."""
    from scipy import ndimage

    resid = img.astype(np.float64)
    Himg, Wimg = resid.shape
    for r in rows:
        x0, y0 = float(r[1]), float(r[2])
        xi, yi = int(round(x0)), int(round(y0))
        xlo, xhi = max(xi - HALF, 0), min(xi + HALF + 1, Wimg)
        ylo, yhi = max(yi - HALF, 0), min(yi + HALF + 1, Himg)
        if xhi - xlo < 5 or yhi - ylo < 5:
            continue
        sz = r[4] + r[5]
        T = templates["small" if sz <= 7 else ("med" if sz <= 11 else "large")]
        Ts = ndimage.shift(T, (y0 - yi, x0 - xi), order=3, mode="constant")
        Ts = Ts[ylo - (yi - HALF):yhi - (yi - HALF), xlo - (xi - HALF):xhi - (xi - HALF)]
        patch = resid[ylo:yhi, xlo:xhi]
        a = float((patch * Ts).sum() / max((Ts * Ts).sum(), 1e-9))
        resid[ylo:yhi, xlo:xhi] = patch - a * Ts
    return np.clip(resid, 0, 255)


def build_residual_store(farm: Path):
    """Detect on residual images; write targets into farm/res/run.zarr."""
    import shutil

    (farm / "res").mkdir(parents=True, exist_ok=True)
    store_path = farm / "res" / "run.zarr"
    if store_path.exists():
        shutil.rmtree(store_path)
    src = RunStore(SRC, mode="r")
    dst = RunStore(store_path, mode="w")
    templates = build_templates(src)
    print("templates built:", {k: int(v.max()) for k, v in templates.items()})
    cpar = make_cpar()
    tpar = _populate_tpar(
        {"targ_rec": dict(gvthres=[3, 3, 3, -999], disco=50, nnmin=3, nnmax=100,
                          nxmin=2, nxmax=20, nymin=2, nymax=20, sumg_min=100, cr_sz=8)}, 3)
    n_det = 0
    for f in FRAMES:
        _pos, ids = src.read_correspondences(f)
        for cam in range(3):
            full = np.asarray(src.root[f"targets/cam_{cam}/frame_{f:06d}"])
            used_idx = np.unique(ids[:, cam][ids[:, cam] >= 0])
            img = io.imread(ROOT / f"img/cam{cam+1}.{f}")
            resid = subtract_blobs(img, full[used_idx], templates)
            t = target_recognition(resid.astype(np.uint8), tpar, cam, cpar)
            arr = np.array(
                [[i, tt.x, tt.y, tt.n, tt.nx, tt.ny, tt.sumg, -1] for i, tt in enumerate(t)]
            ) if len(t) else np.empty((0, 8))
            # target_recognition returns a dummy target when nothing found
            if len(arr) == 1 and arr[0, 3] == 0:
                arr = np.empty((0, 8))
            # drop subtraction artifacts hugging used detections (<2.5 px)
            if len(arr) and len(used_idx):
                from scipy.spatial import cKDTree

                dnear, _ = cKDTree(full[used_idx][:, 1:3]).query(arr[:, 1:3])
                arr = arr[dnear >= 2.5]
                arr[:, 0] = np.arange(len(arr))
            dst.write_targets(cam, f, arr)
            n_det += len(arr)
    print(f"residual detections total: {n_det} ({n_det/145:.1f}/frame all cams)")
    return store_path


def farm_yaml(farm: Path, eps0: float):
    for link, target in (("img", ROOT / "img"), ("cal", ROOT / "cal")):
        p = farm / link
        if p.is_symlink():
            p.unlink()
        elif not p.exists():
            p.symlink_to(target)
    y = yaml.safe_load(open(ROOT / "parameters_Run1.yaml"))
    y["criteria"]["eps0"] = eps0
    y["output"] = {"store": "res/run.zarr"}
    ypath = farm / "parameters_Run1.yaml"
    with open(ypath, "w") as fh:
        yaml.safe_dump(y, fh, default_flow_style=False, sort_keys=False)
    return ypath


def run_batch(farm, ypath, mode):
    cmd = [str(VENV / "openptv2-batch"), str(ypath), "10000", "10144", "--mode", mode]
    print("RUN:", " ".join(cmd))
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=farm)
    print("\n".join((p.stdout + p.stderr).splitlines()[-3:]))
    if p.returncode != 0:
        raise RuntimeError(f"batch {mode} failed")


def stage_stats(store_path, label):
    """New points in store vs R2 particles missed by round 1."""
    r2 = get_r2()
    s1 = RunStore(SRC, mode="r")
    s2 = RunStore(store_path, mode="r")
    tp_new = fp_new = 0
    for fi, f in enumerate(FRAMES):
        ref = r2["xyz"][fi]
        p1, _ = s1.read_correspondences(f)
        _t, _fp, _fn, _e, _pi, ri1 = match_points(p1, ref, 0.5)
        missed = set(np.setdiff1d(np.arange(len(ref)), ri1).tolist())
        p2, _ = s2.read_correspondences(f)
        if len(p2) == 0:
            continue
        _t, _fp, _fn, _e, _pi2, ri2 = match_points(p2, ref, 0.5)
        tp_new += int(sum(1 for r in ri2 if int(r) in missed))
        fp_new += int(len(p2) - sum(1 for r in ri2 if int(r) in missed))
    print(f"{label}: TP_new={tp_new} FP_new={fp_new}")
    return tp_new, fp_new


def main():
    eps0 = float(sys.argv[1]) if len(sys.argv) > 1 else 0.005
    tag = f"r2img_eps{eps0:g}".replace(".", "p")
    farm = ROOT / "benchmark" / "runs" / tag
    farm.mkdir(parents=True, exist_ok=True)
    store_path = build_residual_store(farm)
    ypath = farm_yaml(farm, eps0)
    run_batch(farm, ypath, "match")
    blind_tp, blind_fp = stage_stats(store_path, "blind residual correspondence")

    # --- prediction shake on detections left over after blind matching ---
    import round2_predict as rp
    rp.GATE_PX = 2.0
    rp.MAX_RMS_PX = 0.5
    rp.MAX_PRED_DIST = 0.20
    src = RunStore(SRC, mode="r")
    rstore = RunStore(store_path, mode="r")
    left = {}
    offsets = {}
    for f in FRAMES:
        _p2, ids2 = rstore.read_correspondences(f)
        per = []
        off = []
        for cam in range(3):
            full1 = np.asarray(src.root[f"targets/cam_{cam}/frame_{f:06d}"])
            resid = np.asarray(rstore.root[f"targets/cam_{cam}/frame_{f:06d}"])
            used = set(ids2[:, cam][ids2[:, cam] >= 0].tolist()) if len(ids2) else set()
            keep_local = np.array([i for i in range(len(resid)) if i not in used])
            merged_idx = len(full1) + keep_local
            off.append(len(full1))
            per.append((resid[keep_local][:, 1:3], merged_idx))
        left[f] = per
        offsets[f] = off
    cals = load_cals("cal")
    cpar = make_cpar()
    tracks = round1_tracks(src)
    acc = recover(left, tracks, cals, cpar, interior_only=True)
    n_shake = sum(len(v) for v in acc.values())
    print(f"shake accepted: {n_shake}")

    # --- merge: targets = round1 ++ residual; corr = r1 ++ blind ++ shake ---
    farm2 = ROOT / "benchmark" / "runs" / (tag + "_merged")
    farm2.mkdir(parents=True, exist_ok=True)
    (farm2 / "res").mkdir(exist_ok=True)
    mpath = farm2 / "res" / "run.zarr"
    import shutil
    if mpath.exists():
        shutil.rmtree(mpath)
    dst = RunStore(mpath, mode="w")
    for f in FRAMES:
        pos_parts, ids_parts = [], []
        pos1, ids1 = src.read_correspondences(f)
        pos_parts.append(pos1); ids_parts.append(ids1)
        pos2, ids2 = rstore.read_correspondences(f)
        if len(pos2):
            fin = np.isfinite(pos2).all(axis=1)
            pos2, ids2 = pos2[fin], ids2[fin]
            ids2 = ids2.copy()
            for cam in range(3):
                m = ids2[:, cam] >= 0
                ids2[m, cam] += offsets[f][cam]
            pos_parts.append(pos2); ids_parts.append(ids2)
        if f in acc:
            pos_parts.append(np.array([it[0] for it in acc[f]]))
            ids_parts.append(np.array([it[1] for it in acc[f]]))
        # targets must be y-sorted (trackcorr's 2D search assumes it):
        # sort the concatenated [round1 ++ residual] targets and remap ids
        remapped = []
        for pi, part in enumerate(ids_parts):
            remapped.append(part.copy())
        for cam in range(3):
            full1 = np.asarray(src.root[f"targets/cam_{cam}/frame_{f:06d}"])
            resid = np.asarray(rstore.root[f"targets/cam_{cam}/frame_{f:06d}"])
            both = np.vstack([full1, resid]) if len(resid) else full1
            both = both.copy()
            order = np.lexsort((both[:, 1], both[:, 2]))  # by y, then x
            inv = np.empty(len(both), int)
            inv[order] = np.arange(len(both))  # old index -> sorted position
            both = both[order]
            both[:, 0] = np.arange(len(both))
            dst.write_targets(cam, f, both)
            for part in remapped:
                if len(part):
                    m = part[:, cam] >= 0
                    part[m, cam] = inv[part[m, cam]]
        dst.write_correspondences(
            f, np.vstack(pos_parts), np.vstack(remapped))
    ypath2 = farm_yaml(farm2, eps0)
    run_batch(farm2, ypath2, "tracking")
    res = score_store(mpath, 10000, 10144)
    out = dict(variant=tag + "_merged", cal="cal",
               overrides={"round2": f"image subtraction + blind eps0={eps0} + shake interior"},
               first=10000, last=10144, **res)
    print(json.dumps(out, indent=1))
    with open(ROOT / "benchmark" / "results" / "variants.jsonl", "a") as fh:
        fh.write(json.dumps(out) + "\n")
    with open(ROOT / "benchmark" / "results" / f"{tag}.json", "w") as fh:
        json.dump(dict(blind_tp=blind_tp, blind_fp=blind_fp, shake_n=n_shake, merged=res),
                  fh, indent=1)


if __name__ == "__main__":
    main()
