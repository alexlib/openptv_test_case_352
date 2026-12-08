"""Interactive 3D trajectory plot: dashed = ground truth (R2 re-triangulated
reference, NN-linked), solid = openptv2 measurement (res/run.zarr trajectories).
Both colour-coded by per-point speed [mm/frame].

Output: benchmark/trajectories_3d.html (self-contained plotly).

Run: ../openptv2/.venv/bin/python benchmark/make_trajectory_plot.py
"""
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT  # noqa: E402
from run_variant import get_r2, gt_tracks  # noqa: E402

from openptv2.storage import RunStore  # noqa: E402

MIN_LEN = 5
DASH_FRAC = 0.55  # portion of each GT step drawn (rest is the dash gap)


def track_speeds(pos):
    """Per-point speed [mm/frame] via central differences."""
    n = len(pos)
    if n < 2:
        return np.zeros(n)
    v = np.zeros(n)
    d = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    v[0] = d[0]
    v[-1] = d[-1]
    if n > 2:
        v[1:-1] = np.linalg.norm(pos[2:] - pos[:-2], axis=1) / 2.0
    return v


def build_trace(tracks, name, dashed, vmin, vmax):
    """tracks: list of (times, pos_mm). Returns Scatter3d with NaN-separated
    segments; vertices coloured by speed via line colorscale."""
    xs, ys, zs, cs, hover = [], [], [], [], []
    for tid, (times, pos) in enumerate(tracks):
        spd = track_speeds(pos)
        for i in range(len(pos) - 1):
            if times[i + 1] - times[i] != 1:
                continue
            p0, p1 = pos[i], pos[i + 1]
            s0, s1 = spd[i], spd[i + 1]
            if dashed:
                p1 = p0 + DASH_FRAC * (p1 - p0)
                s1 = s0 + DASH_FRAC * (s1 - s0)
            xs += [round(float(p0[0]), 3), round(float(p1[0]), 3), None]
            ys += [round(float(p0[1]), 3), round(float(p1[1]), 3), None]
            zs += [round(float(p0[2]), 3), round(float(p1[2]), 3), None]
            cs += [round(float(s0), 3), round(float(s1), 3), round(float(s0), 3)]
            for tt, pp, ss in ((times[i], p0, s0), (times[i + 1], p1, s1)):
                hover.append(
                    f"{name}<br>track {tid}<br>frame {tt}<br>"
                    f"pos ({pp[0]:.2f}, {pp[1]:.2f}, {pp[2]:.2f}) mm<br>"
                    f"speed {ss:.3f} mm/frame"
                )
            hover.append("")
    return go.Scatter3d(
        x=xs, y=ys, z=zs,
        mode="lines",
        line=dict(width=2.5, color=cs, colorscale="Turbo", cmin=vmin, cmax=vmax,
                  showscale=True, colorbar=dict(title="speed<br>[mm/frame]")),
        hoverinfo="text",
        hovertext=hover,
        name=name,
        legendgroup=name,
        showlegend=True,
    )


def pred_tracks(store_path):
    s = RunStore(store_path, mode="r")
    t = s.root["trajectories"]
    tid = np.asarray(t["trajid"][:])
    tt = np.asarray(t["time"][:])
    tp = np.asarray(t["pos"][:]) * 1000.0  # store trajectories in metres -> mm
    tracks = []
    for id_ in np.unique(tid):
        sel = np.where(tid == id_)[0]
        order = sel[np.argsort(tt[sel])]
        if len(order) >= MIN_LEN:
            tracks.append((tt[order].astype(int), tp[order]))
    return tracks


def gt_tracks_r2():
    r2 = get_r2()
    xyz = r2["xyz"]
    ids = gt_tracks(xyz)
    by_id = {}
    for fi, (pts, idarr) in enumerate(zip(xyz, ids)):
        for k, tid_ in enumerate(idarr):
            by_id.setdefault(int(tid_), []).append((10000 + fi, pts[k]))
    tracks = []
    for rows in by_id.values():
        if len(rows) >= MIN_LEN:
            rows.sort()
            tracks.append((np.array([r[0] for r in rows]),
                           np.array([r[1] for r in rows])))
    return tracks


def main():
    pred = pred_tracks(ROOT / "res" / "run.zarr")
    gt = gt_tracks_r2()
    all_speeds = np.concatenate(
        [track_speeds(p) for _t, p in pred] + [track_speeds(p) for _t, p in gt]
    )
    vmax = float(np.percentile(all_speeds, 99.5))
    print(f"pred tracks={len(pred)} ({sum(len(p) for _t,p in pred)} pts), "
          f"GT tracks={len(gt)} ({sum(len(p) for _t,p in gt)} pts), vmax={vmax:.2f} mm/fr")
    fig = go.Figure()
    fig.add_trace(build_trace(gt, "Ground truth (dashed)", dashed=True, vmin=0.0, vmax=vmax))
    fig.add_trace(build_trace(pred, "openptv2 measurement (solid)", dashed=False, vmin=0.0, vmax=vmax))
    fig.update_layout(
        title=(
            "Case 352 trajectories — dashed: ground truth (R2, re-triangulated reference), "
            "solid: openptv2 (trackcorr). Colour = speed [mm/frame]. "
            f"Tracks ≥ {MIN_LEN} points."
        ),
        scene=dict(
            xaxis_title="x [mm]", yaxis_title="y [mm]", zaxis_title="z [mm]",
            aspectmode="data",
        ),
        legend=dict(x=0.01, y=0.99),
        margin=dict(l=0, r=0, t=70, b=0),
        updatemenus=[dict(
            type="buttons", direction="left", x=0.01, y=0.01, xanchor="left", yanchor="bottom", showactive=True,
            buttons=[
                dict(label="both", method="update", args=[{"visible": [True, True]}]),
                dict(label="GT only", method="update", args=[{"visible": [True, False]}]),
                dict(label="measured only", method="update", args=[{"visible": [False, True]}]),
            ],
        )],
    )
    out = ROOT / "benchmark" / "trajectories_3d.html"
    fig.write_html(out, include_plotlyjs="inline", full_html=True)
    print("wrote", out, f"({out.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
