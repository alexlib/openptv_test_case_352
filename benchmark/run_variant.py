"""Run one batch variant in a symlink farm and score it against R1/R2.

Usage:
  ../openptv2/.venv/bin/python benchmark/run_variant.py NAME CAL OVERRIDES_JSON [FIRST LAST]
  CAL: cal | central
  OVERRIDES_JSON: e.g. '{"criteria": {"eps0": 0.05}}'

Farm: benchmark/runs/NAME/ with symlinks img->ROOT/img, cal->ROOT/<caldir>,
variant YAML (output.store=res/run.zarr), real res/ for outputs.
Scoring: per-frame point P/R/F1 + TP position RMS vs R1 (ptc as given) and
R2 (GT 2D re-triangulated with cal/ calibration), plus tracking-link P/R
against NN-linked R2 reference tracks. Results appended to
benchmark/results/variants.jsonl.
"""
import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, build_r2, load_gt, match_points  # noqa: E402

VENV = ROOT.parent / "openptv2" / ".venv" / "bin"
R2_CACHE = ROOT / "benchmark" / "results" / "r2.pkl"


def get_r2():
    if R2_CACHE.exists():
        with open(R2_CACHE, "rb") as f:
            return pickle.load(f)
    print("building R2 reference (re-triangulating GT 2D with cal/ calibration)...")
    xyz, masks, rmss = build_r2("cal", rms_max=1.0)
    data = dict(xyz=xyz, masks=masks, rmss=rmss)
    with open(R2_CACHE, "wb") as f:
        pickle.dump(data, f)
    keep = sum(int(m.sum()) for m in masks)
    tot = sum(len(m) for m in masks)
    print(f"R2: kept {keep}/{tot} GT particles (reproj rms<=1px), "
          f"dropped {tot-keep}")
    return data


def gt_tracks(r2_xyz, tol=1.0):
    """NN-link R2 points frame to frame -> track id per point."""
    from scipy.spatial import cKDTree

    ids = []
    next_id = 0
    prev_ids = None
    for fi, xyz in enumerate(r2_xyz):
        cur = np.full(len(xyz), -1, int)
        if prev_ids is not None and len(xyz) and len(r2_xyz[fi - 1]):
            d, j = cKDTree(r2_xyz[fi - 1]).query(xyz)
            # mutual nearest
            d2, j2 = cKDTree(xyz).query(r2_xyz[fi - 1])
            for k in range(len(xyz)):
                if d[k] < tol and j2[j[k]] == k:
                    cur[k] = prev_ids[j[k]]
        for k in range(len(xyz)):
            if cur[k] < 0:
                cur[k] = next_id
                next_id += 1
        ids.append(cur)
        prev_ids = cur
    return ids


def build_farm(name, cal_name, overrides):
    farm = ROOT / "benchmark" / "runs" / name
    farm.mkdir(parents=True, exist_ok=True)
    caldir = {"cal": "cal", "central": "cal_with_central_points"}[cal_name]
    for link, target in (("img", ROOT / "img"), ("cal", ROOT / caldir)):
        p = farm / link
        if p.is_symlink() or p.exists():
            if p.is_symlink():
                p.unlink()
        p.symlink_to(target)
    y = yaml.safe_load(open(ROOT / "parameters_Run1.yaml"))
    for sec, kv in (overrides or {}).items():
        y.setdefault(sec, {}).update(kv)
    y["output"] = {"store": "res/run.zarr"}
    ypath = farm / "parameters_Run1.yaml"
    with open(ypath, "w") as f:
        yaml.safe_dump(y, f, default_flow_style=False, sort_keys=False)
    return farm, ypath


def run_batch(farm, ypath, first, last):
    cmd = [str(VENV / "openptv2-batch"), str(ypath), str(first), str(last)]
    print("RUN:", " ".join(cmd))
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=farm)
    tail = "\n".join((p.stdout + p.stderr).splitlines()[-5:])
    print(tail)
    if p.returncode != 0:
        raise RuntimeError(f"batch failed rc={p.returncode}")
    return farm / "res" / "run.zarr"


def score_store(store_path, first, last, tol=0.5):
    from openptv2.storage import RunStore

    r2 = get_r2()
    r2_xyz = r2["xyz"]
    gt_frames = load_gt()
    r2_ids = gt_tracks(r2_xyz)
    # R2 track link set: (frame, idx_in_frame) -> track id already in r2_ids
    store = RunStore(store_path, mode="r")
    frames = list(range(first, last + 1))
    fi0 = first - 10000
    res = {}
    for ref_name, ref_xyz_list in (("R1", [fr["xyz"] for fr in gt_frames]),
                                   ("R2", r2_xyz)):
        TP = FP = FN = 0
        errs = []
        per_frame = []
        for fi, f in enumerate(frames):
            pos, _ids = store.read_correspondences(f)
            ref = ref_xyz_list[fi0 + fi]
            tp, fp, fn, e, _pi, _ri = match_points(pos, ref, tol)
            TP += tp; FP += fp; FN += fn; errs.append(e) if len(e) else None
            per_frame.append((tp, fp, fn))
        errs = np.concatenate([e for e in errs if e is not None and len(e)]) if errs else np.array([])
        res[ref_name] = dict(
            tp=int(TP), fp=int(FP), fn=int(FN),
            prec=TP / max(TP + FP, 1), rec=TP / max(TP + FN, 1),
            f1=2 * TP / max(2 * TP + FP + FN, 1),
            rms=float(np.sqrt(np.mean(errs**2))) if len(errs) else float("nan"),
            med=float(np.median(errs)) if len(errs) else float("nan"),
        )
    # tracking links vs R2, from the trajectories table
    link_tp = link_fp = 0
    gt_links = 0
    traj = store.root["trajectories"]
    t_id = np.asarray(traj["trajid"][:])
    t_time = np.asarray(traj["time"][:])
    t_pos = np.asarray(traj["pos"][:]) * 1000.0  # trajectories are stored in metres
    # map each trajectory row to an R2 track id (or -1)
    row_gtid = np.full(len(t_pos), -1, int)
    for fi, f in enumerate(frames):
        sel = np.where(t_time == f)[0]
        if len(sel) == 0:
            continue
        _tp, _fp, _fn, _e, pi, ri = match_points(t_pos[sel], r2_xyz[fi0 + fi], tol)
        if len(pi):
            row_gtid[sel[pi]] = r2_ids[fi0 + fi][ri]
    order = np.lexsort((t_time, t_id))
    for tid in np.unique(t_id):
        rows = order[t_id[order] == tid]
        tt = t_time[rows]
        for a_, b_ in zip(rows[:-1], rows[1:]):
            if t_time[b_] - t_time[a_] != 1:
                continue
            ga, gb = row_gtid[a_], row_gtid[b_]
            if ga >= 0 and ga == gb:
                link_tp += 1
            else:
                link_fp += 1
    for fi in range(fi0, fi0 + len(frames) - 1):
        a, b = r2_ids[fi], r2_ids[fi + 1]
        gt_links += int(np.sum((b[None, :] == a[:, None]).any(axis=0)))
    n_traj = int(len(np.unique(t_id))) if len(t_id) else 0
    res["links"] = dict(tp=int(link_tp), fp=int(link_fp),
                        gt_links=int(gt_links), n_traj=n_traj,
                        link_rec=link_tp / max(gt_links, 1),
                        link_prec=link_tp / max(link_tp + link_fp, 1))
    return res


def main():
    name = sys.argv[1]
    cal_name = sys.argv[2] if len(sys.argv) > 2 else "cal"
    overrides = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    first = int(sys.argv[4]) if len(sys.argv) > 4 else 10000
    last = int(sys.argv[5]) if len(sys.argv) > 5 else 10144
    farm, ypath = build_farm(name, cal_name, overrides)
    store_path = run_batch(farm, ypath, first, last)
    res = score_store(store_path, first, last)
    out = dict(variant=name, cal=cal_name, overrides=overrides,
               first=first, last=last, **res)
    print(json.dumps(out, indent=1))
    with open(ROOT / "benchmark" / "results" / "variants.jsonl", "a") as fh:
        fh.write(json.dumps(out) + "\n")
    return out


if __name__ == "__main__":
    main()
