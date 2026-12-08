"""Trajectory plot via postptv/flowtracks (pyvista).

Builds mm-unit zarr stores in the flowtracks trajectories schema
(pos/vel/time/trajid + *_units attrs) for:
  - pred: openptv2 res/run.zarr trajectories (pos m -> mm, vel recomputed
    by finite differences; the store's vel is unfilled zeros)
  - GT:   R2 re-triangulated reference tracks (NN-linked), with each track
    broken into dash pieces (55% of each step kept) so the native polyline
    renderer draws them dashed
then renders side-by-side panels with flowtracks.graphics.plot_trajectories_3d
(scalars="speed"), shared colour limits.

Run with the postptv venv:
  ../postptv/.venv/bin/python benchmark/make_trajectory_plot_flowtracks.py
Outputs: benchmark/gt_r2_dashed.zarr, benchmark/pred_mm.zarr,
         benchmark/trajectories_flowtracks.png
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import zarr

sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from run_variant import get_r2, gt_tracks  # noqa: E402

MIN_LEN = 5
DASH_FRAC = 0.55


def track_vel(pos):
    """Central-difference velocity [mm/frame]."""
    n = len(pos)
    vel = np.zeros_like(pos)
    if n < 2:
        return vel
    vel[0] = pos[1] - pos[0]
    vel[-1] = pos[-1] - pos[-2]
    if n > 2:
        vel[1:-1] = (pos[2:] - pos[:-2]) / 2.0
    return vel


def write_store(path, rows):
    """rows: list of (trajid, times, pos_mm[, vel_mm]). Writes flowtracks-schema zarr."""
    if Path(path).exists():
        shutil.rmtree(path)
    pos = np.vstack([r[2] for r in rows]) if rows else np.empty((0, 3))
    vel = np.vstack([
        r[3] if len(r) > 3 else track_vel(r[2]) for r in rows
    ]) if rows else np.empty((0, 3))
    time = np.concatenate([r[1] for r in rows]) if rows else np.empty(0, int)
    trajid = np.concatenate(
        [np.full(len(r[1]), r[0], np.int64) for r in rows]) if rows else np.empty(0, np.int64)
    g = zarr.open_group(str(path), mode="w")
    t = g.create_group("trajectories")
    t.create_array("pos", data=pos)
    t.create_array("vel", data=vel)
    t.create_array("time", data=time.astype(np.int64))
    t.create_array("trajid", data=trajid)
    t.attrs["pos_units"] = "mm"
    t.attrs["vel_units"] = "mm frame-1"
    t.attrs["time_units"] = "frame"
    return pos, vel


def pred_rows():
    src = zarr.open_group(str(ROOT / "res" / "run.zarr"), mode="r")
    t = src["trajectories"]
    tid = np.asarray(t["trajid"][:])
    tt = np.asarray(t["time"][:])
    tp = np.asarray(t["pos"][:]) * 1000.0  # store is in metres
    rows = []
    for id_ in np.unique(tid):
        sel = np.where(tid == id_)[0]
        order = sel[np.argsort(tt[sel])]
        if len(order) >= MIN_LEN:
            rows.append((int(id_), tt[order].astype(int), tp[order]))
    return rows


def gt_rows(dashed=True):
    r2 = get_r2()
    xyz = r2["xyz"]
    ids = gt_tracks(xyz)
    by_id = {}
    for fi, (pts, idarr) in enumerate(zip(xyz, ids)):
        for k, tid_ in enumerate(idarr):
            by_id.setdefault(int(tid_), []).append((10000 + fi, pts[k]))
    rows = []
    for tid_, pts in by_id.items():
        if len(pts) < MIN_LEN:
            continue
        pts.sort(key=lambda r: r[0])
        times = np.array([p[0] for p in pts])
        pos = np.array([p[1] for p in pts])
        if not dashed:
            rows.append((tid_, times, pos))
            continue
        # break into dash pieces: one 2-point "track" per kept sub-segment;
        # velocities carry the FULL step velocity (not the shortened piece)
        vel_full = track_vel(pos)
        piece = 0
        for i in range(len(pos) - 1):
            if times[i + 1] - times[i] != 1:
                continue
            p1 = pos[i] + DASH_FRAC * (pos[i + 1] - pos[i])
            rows.append((tid_ * 1000 + piece, np.array([times[i], times[i]]),
                         np.array([pos[i], p1]),
                         np.array([vel_full[i], vel_full[i]])))
            piece += 1
    return rows


def main():
    prows = pred_rows()
    grows = gt_rows(dashed=True)
    gfull = gt_rows(dashed=False)
    ppos, pvel = write_store(ROOT / "benchmark" / "pred_mm.zarr", prows)
    write_store(ROOT / "benchmark" / "gt_r2_dashed.zarr", grows)
    # shared speed limit from both full track sets
    speeds = np.concatenate([
        np.linalg.norm(track_vel(p), axis=1) for _i, _t, p in prows + gfull
    ])
    vmax = float(np.percentile(speeds, 99.5))
    print(f"pred tracks={len(prows)} pts={len(ppos)}, GT dash pieces={len(grows)}, "
          f"vmax(99.5%)={vmax:.3f} mm/frame")

    import pyvista as pv
    from flowtracks.graphics import plot_trajectories_3d

    plotter = pv.Plotter(shape=(1, 2), off_screen=True, window_size=(1800, 900))
    plotter.subplot(0, 0)
    plot_trajectories_3d(
        str(ROOT / "benchmark" / "gt_r2_dashed.zarr"),
        scalars="speed", cmap="turbo", clim=(0, vmax), line_width=2,
        point_size=2, plotter=plotter, show=False,
        title="Ground truth (dashed, R2 reference)",
        units={"pos": "mm", "vel": "mm frame-1", "time": "frame"},
    )
    plotter.subplot(0, 1)
    plot_trajectories_3d(
        str(ROOT / "benchmark" / "pred_mm.zarr"),
        scalars="speed", cmap="turbo", clim=(0, vmax), line_width=2,
        point_size=2, plotter=plotter, show=False,
        title="openptv2 measurement (solid, trackcorr)",
        units={"pos": "mm", "vel": "mm frame-1", "time": "frame"},
    )
    out = ROOT / "benchmark" / "trajectories_flowtracks.png"
    # explicit shared viewpoint for both panels (volume is ~±13 mm)
    cam = ((58.0, -34.0, 42.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    for si in (0, 1):
        plotter.subplot(0, si)
        plotter.camera_position = cam
        plotter.show_grid(xtitle="x [mm]", ytitle="y [mm]", ztitle="z [mm]",
                          fmt="%.0f", n_xlabels=3, n_ylabels=3, n_zlabels=3)
    plotter.screenshot(str(out))
    print("wrote", out)


if __name__ == "__main__":
    main()
