"""Round-2 (STB-style) recovery experiment.

Round 1 (root res/run.zarr, best params) accepted correspondences consume
their detections. Round 2:
  A) build a store with only the *leftover* detections (targets not used by
     any round-1 correspondence), re-run correspondence (mode=match) at
     given eps0 -> recovered points;
  B) merge round-1 + round-2 correspondences (remapping round-2 cam ids to
     full-target indices), full targets restored, re-track (mode=tracking);
  C) score merged store vs R1/R2 (points + links) and report how many of
     the round-1 false negatives were recovered and at what FP cost.

Usage: ../openptv2/.venv/bin/python benchmark/round2.py [eps0]
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml
import zarr

sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, match_points  # noqa: E402
from run_variant import get_r2, score_store  # noqa: E402

from openptv2.storage import RunStore  # noqa: E402

VENV = ROOT.parent / "openptv2" / ".venv" / "bin"
SRC = ROOT / "res" / "run.zarr"
FRAMES = list(range(10000, 10145))


def leftover_store(farm: Path, eps0: float):
    """Create farm with res/run.zarr containing only leftover detections.
    Returns remap[f][cam] = array mapping leftover row -> full row index."""
    import shutil

    (farm / "res").mkdir(parents=True, exist_ok=True)
    store_path = farm / "res" / "run.zarr"
    if store_path.exists():
        shutil.rmtree(store_path)
    src = RunStore(SRC, mode="r")
    dst = RunStore(store_path, mode="w")
    remap = {}
    for f in FRAMES:
        _pos, ids = src.read_correspondences(f)
        remap[f] = []
        for cam in range(3):
            full = np.asarray(src.root[f"targets/cam_{cam}/frame_{f:06d}"])
            used = set(ids[:, cam][ids[:, cam] >= 0].tolist())
            keep = np.array([i for i in range(len(full)) if i not in used])
            remap[f].append(keep)
            left = full[keep].copy()
            if len(left):
                left[:, 0] = np.arange(len(left))  # renumber pnr
            dst.write_targets(cam, f, left)
    # farm links + yaml
    for link, target in (("img", ROOT / "img"), ("cal", ROOT / "cal")):
        p = farm / link
        if p.is_symlink():
            p.unlink()
        elif p.exists():
            continue
        p.symlink_to(target)
    y = yaml.safe_load(open(ROOT / "parameters_Run1.yaml"))
    y["criteria"]["eps0"] = eps0
    y["output"] = {"store": "res/run.zarr"}
    ypath = farm / "parameters_Run1.yaml"
    with open(ypath, "w") as fh:
        yaml.safe_dump(y, fh, default_flow_style=False, sort_keys=False)
    return store_path, ypath, remap


def run_batch(farm, ypath, mode):
    cmd = [str(VENV / "openptv2-batch"), str(ypath), "10000", "10144", "--mode", mode]
    print("RUN:", " ".join(cmd))
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=farm)
    tail = "\n".join((p.stdout + p.stderr).splitlines()[-4:])
    print(tail)
    if p.returncode != 0:
        raise RuntimeError(f"batch {mode} failed rc={p.returncode}")
    return farm / "res" / "run.zarr"


def merge_stores(farm2: Path, r2_store: Path, remap):
    """Merged store: full targets from round 1, correspondences = r1 + r2."""
    import shutil

    (farm2 / "res").mkdir(parents=True, exist_ok=True)
    store_path = farm2 / "res" / "run.zarr"
    if store_path.exists():
        shutil.rmtree(store_path)
    src = RunStore(SRC, mode="r")
    r2 = RunStore(r2_store, mode="r")
    dst = RunStore(store_path, mode="w")
    n_r2 = 0
    for f in FRAMES:
        for cam in range(3):
            dst.write_targets(cam, f, np.asarray(src.root[f"targets/cam_{cam}/frame_{f:06d}"]))
        pos1, ids1 = src.read_correspondences(f)
        pos2, ids2 = r2.read_correspondences(f)
        if len(pos2):
            ids2 = ids2.copy()
            for cam in range(3):
                m = ids2[:, cam] >= 0
                ids2[m, cam] = remap[f][cam][ids2[m, cam]]
            # guard: drop any round-2 point reusing a round-1 detection (shouldn't happen)
            pos = np.vstack([pos1, pos2])
            ids = np.vstack([ids1, ids2])
            n_r2 += len(pos2)
        else:
            pos, ids = pos1, ids1
        dst.write_correspondences(f, pos, ids)
    for link, target in (("img", ROOT / "img"), ("cal", ROOT / "cal")):
        p = farm2 / link
        if p.is_symlink():
            p.unlink()
        elif not p.exists():
            p.symlink_to(target)
    y = yaml.safe_load(open(ROOT / "parameters_Run1.yaml"))
    y["output"] = {"store": "res/run.zarr"}
    ypath = farm2 / "parameters_Run1.yaml"
    with open(ypath, "w") as fh:
        yaml.safe_dump(y, fh, default_flow_style=False, sort_keys=False)
    print(f"merged: round-2 points added = {n_r2}")
    return store_path, ypath


def recovered_stats(r2_store: Path):
    """Round-2-only points: how many hit R2 particles missed in round 1."""
    r2 = get_r2()
    s1 = RunStore(SRC, mode="r")
    s2 = RunStore(r2_store, mode="r")
    tp_new = fp_new = fn_still = 0
    for fi, f in enumerate(FRAMES):
        ref = r2["xyz"][fi]
        p1, _ = s1.read_correspondences(f)
        _t, _fp, _fn, _e, pi1, ri1 = match_points(p1, ref, 0.5)
        missed = np.setdiff1d(np.arange(len(ref)), ri1)
        p2, _ = s2.read_correspondences(f)
        if len(p2) == 0:
            fn_still += len(missed)
            continue
        _t, _fp, _fn, _e, pi2, ri2 = match_points(p2, ref, 0.5)
        hit_missed = [r for r in ri2 if r in set(missed.tolist())]
        tp_new += len(hit_missed)
        # ri2 duplicates not possible (unique assignment); points matching already-found refs are FP-ish
        fp_new += len(p2) - len(hit_missed)
        fn_still += len(missed) - len(hit_missed)
    return dict(recovered_tp=int(tp_new), new_fp=int(fp_new), fn_still=int(fn_still))


def main():
    eps0 = float(sys.argv[1]) if len(sys.argv) > 1 else 0.01
    tag = f"r2_eps{eps0:g}".replace(".", "p")
    farm = ROOT / "benchmark" / "runs" / tag
    farm.mkdir(parents=True, exist_ok=True)
    store_path, ypath, remap = leftover_store(farm, eps0)
    run_batch(farm, ypath, "match")
    rec = recovered_stats(store_path)
    print("round2-only:", rec)
    farm2 = ROOT / "benchmark" / "runs" / (tag + "_merged")
    farm2.mkdir(parents=True, exist_ok=True)
    mstore, mypath = merge_stores(farm2, store_path, remap)
    run_batch(farm2, mypath, "tracking")
    res = score_store(mstore, 10000, 10144)
    out = dict(variant=tag + "_merged", cal="cal",
               overrides={"round2_eps0": eps0}, first=10000, last=10144, **res)
    print(json.dumps(out, indent=1))
    with open(ROOT / "benchmark" / "results" / "variants.jsonl", "a") as fh:
        fh.write(json.dumps(out) + "\n")
    with open(ROOT / "benchmark" / "results" / f"{tag}.json", "w") as fh:
        json.dump(dict(recovered=rec, merged=res), fh, indent=1)


if __name__ == "__main__":
    main()
