"""Figures + markdown table for the benchmark study from variants.jsonl,
analysis.json, and a quick calibration recomputation."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, load_gt, load_cals, make_cpar, match_points  # noqa: E402
from calibration_eval import load_legacy_cal_targets, load_plate, project  # noqa: E402

FIG = ROOT / "benchmark" / "figures"
FIG.mkdir(exist_ok=True)
RES = ROOT / "benchmark" / "results"

plt.rcParams.update({"font.size": 10, "figure.dpi": 150})


def fig_calibration():
    cpar = make_cpar()
    _ids, plate = load_plate()
    names = {"cal": load_cals("cal"), "central": load_cals("central")}
    errs = {}
    for nm, cals in names.items():
        per_cam = []
        for ci in range(3):
            proj = project(cals[ci], cpar, plate)
            det = load_legacy_cal_targets(ci + 1)
            D = np.linalg.norm(proj[:, None, :] - det[None, :, :], axis=2)
            ri, cj = linear_sum_assignment(D)
            d = D[ri, cj]
            d = d[d < 5.0]
            per_cam.append(float(np.sqrt(np.mean(d**2))))
        errs[nm] = per_cam
    x = np.arange(3)
    w = 0.35
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.bar(x - w / 2, errs["cal"], w, label="cal/*.ori (plate fit)")
    ax.bar(x + w / 2, errs["central"], w, label="cal_with_central_points/*.ori")
    ax.set_xticks(x, ["cam1", "cam2", "cam3"])
    ax.set_ylabel("plate reprojection RMS [px]")
    ax.set_title("Calibration plate residuals (27 known points, legacy detections)")
    ax.legend()
    for i, v in enumerate(errs["cal"]):
        ax.text(i - w / 2, v + 0.03, f"{v:.3f}", ha="center", fontsize=8)
    for i, v in enumerate(errs["central"]):
        ax.text(i + w / 2, v + 0.03, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_ylim(0, max(errs["central"]) * 1.25)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_calibration.png")
    plt.close(fig)
    return errs


def variant_table():
    rows = [json.loads(l) for l in open(RES / "variants.jsonl")]
    seen = {}
    order = []
    for r in rows:
        if r["variant"] not in seen:
            order.append(r["variant"])
        seen[r["variant"]] = r
    lines = [
        "| variant | R2 P | R2 R | R2 F1 | R2 rms [mm] | link R | link P |",
        "|---|---|---|---|---|---|---|",
    ]
    for n in order:
        r = seen[n]
        lines.append(
            f"| {n} | {r['R2']['prec']:.3f} | {r['R2']['rec']:.3f} | {r['R2']['f1']:.3f} "
            f"| {r['R2']['rms']:.3f} | {r['links']['link_rec']:.3f} | {r['links']['link_prec']:.3f} |"
        )
    (RES / "variants_table.md").write_text("\n".join(lines) + "\n")
    return seen, order


def fig_variants(seen, order):
    sel = [n for n in order if n.startswith("v") and n not in ("v5_vol_eps05_cn002",)]
    f1 = [seen[n]["R2"]["f1"] for n in sel]
    lr = [seen[n]["links"]["link_rec"] for n in sel]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, vals, ttl in ((axes[0], f1, "points F1 vs R2"), (axes[1], lr, "link recall vs R2")):
        ax.bar(range(len(sel)), vals)
        ax.set_xticks(range(len(sel)), sel, rotation=60, ha="right", fontsize=7)
        ax.set_title(ttl)
        ax.set_ylim(0.75, 1.0)
    axes[0].set_ylabel("score")
    fig.tight_layout()
    fig.savefig(FIG / "fig2_variants.png")
    plt.close(fig)


def fig_error_budget(analysis):
    fn = analysis["fn_by_detection_cams"]
    labels = ["detected\n3 cams\n(correspondence\nrejected)", "detected\n2 cams",
              "detected\n1 cam", "detected\n0 cams\n(detection miss)"]
    vals = [fn.get("detected_in_3_cams", 0), fn.get("detected_in_2_cams", 0),
            fn.get("detected_in_1_cams", 0), fn.get("detected_in_0_cams", 0)]
    fp_total = analysis["fp_total"]
    fp_dropped = analysis["fp_explained_by_dropped_gt"]
    ghost_est = 13.34 * 145
    fp_rest = max(fp_total - fp_dropped - ghost_est, 0)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    axes[0].bar(range(4), vals)
    axes[0].set_xticks(range(4), labels, fontsize=8)
    axes[0].set_ylabel("R2 particles missed [count]")
    axes[0].set_title(f"False negatives by detection coverage (n={sum(vals)})")
    axes[1].bar(["dropped-GT\nreconstructions", "ghosts\n(shuffle control,\nest.)",
                 "GT-missed real\nparticles (est.)"],
                [fp_dropped, ghost_est, fp_rest])
    axes[1].set_ylabel("predicted points [count]")
    axes[1].set_title(f"False positives vs R2 decomposed (n={fp_total})")
    fig.tight_layout()
    fig.savefig(FIG / "fig3_error_budget.png")
    plt.close(fig)


def fig_frame_and_err():
    from run_variant import get_r2
    from openptv2.storage import RunStore

    r2 = get_r2()
    s = RunStore(ROOT / "res" / "run.zarr", mode="r")
    fi = 72
    f = 10000 + fi
    pos, _ = s.read_correspondences(f)
    ref = r2["xyz"][fi]
    _t, _fp, _fn, errs, pi, ri = match_points(pos, ref, 0.5)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter(ref[:, 0], ref[:, 1], s=8, c="0.7", label="R2 reference")
    axes[0].scatter(pos[pi, 0], pos[pi, 1], s=8, c="tab:blue", label="TP")
    unmatched = np.setdiff1d(np.arange(len(pos)), pi)
    axes[0].scatter(pos[unmatched, 0], pos[unmatched, 1], s=14, c="tab:red", marker="x", label="FP")
    miss = np.setdiff1d(np.arange(len(ref)), ri)
    axes[0].scatter(ref[miss, 0], ref[miss, 1], s=22, c="none", edgecolors="k", label="FN")
    axes[0].set_xlabel("x [mm]"); axes[0].set_ylabel("y [mm]")
    axes[0].set_title(f"Frame {f}: reconstruction vs R2 (x-y projection)")
    axes[0].legend(markerscale=1.2, fontsize=8)
    axes[0].set_aspect("equal")
    # error histogram from final analysis run: recompute TP errors all frames quickly? use stored per-frame errs of this frame only for shape; better recompute aggregate in analysis (already median/p90). Use this-frame errs as illustrative? -> recompute full quickly:
    all_errs = []
    for j in range(145):
        p, _ = s.read_correspondences(10000 + j)
        _t, _f, _n, e, _pi, _ri = match_points(p, r2["xyz"][j], 0.5)
        if len(e):
            all_errs.append(e)
    all_errs = np.concatenate(all_errs)
    axes[1].hist(all_errs * 1000, bins=np.logspace(0, 2.7, 40))
    axes[1].set_xscale("log")
    axes[1].set_xlabel("TP position error [µm, log]")
    axes[1].set_ylabel("count")
    axes[1].set_title("Position error of matched points vs R2 (all frames)")
    fig.tight_layout()
    fig.savefig(FIG / "fig4_frame_and_err.png")
    plt.close(fig)
    return all_errs


if __name__ == "__main__":
    errs = fig_calibration()
    print("calibration plate RMS:", errs)
    seen, order = variant_table()
    fig_variants(seen, order)
    analysis = json.load(open(RES / "analysis.json"))
    fig_error_budget(analysis)
    e = fig_frame_and_err()
    print(f"TP errors µm: median={np.median(e)*1000:.1f} p90={np.percentile(e,90)*1000:.1f} p99={np.percentile(e,99)*1000:.1f}")
    print("figures in", FIG)
