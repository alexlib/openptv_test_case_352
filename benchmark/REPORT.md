# OpenPTV2 on Synthetic Case 352 — Full Benchmark Report

**Dataset:** PIV-3D synthetic case 352 (three cameras, 256×256 px, 145 frames)
**Software:** openptv2 0.6.2.dev72 (editable sibling checkout `../openptv2`), Python 3.13, macOS arm64
**Date:** 2026-12-08
**Companion document:** `MANUSCRIPT_DRAFT.md` (paper draft distilled from this report)

---

## Executive summary

The case-352 dataset was migrated from its legacy OpenPTV `.par` layout to the
openptv2 YAML layout, its calibration was independently verified against the
known 27-point calibration cube, and the full detection → correspondence →
tracking pipeline was swept over 29 configurations and scored against the
historical reference reconstruction (`ptc/*.dat`) and a re-triangulated
version of it. The final configuration (`parameters_Run1.yaml` + `res/run.zarr`)
achieves, against the re-triangulated reference: **precision 0.890, recall
0.971, F1 0.929** for 3D points; **link recall 0.941, link precision 0.852**;
median position error **3.1 µm** (RMS 0.031 mm). Three second-round
(STB-style) variants were implemented and measured; none improves F1, so the
tuned round-1 configuration is retained as final. Two openptv2 defects were
found and characterised (a three-camera crash in the `two_phase` tracker,
with a patch supplied; a metres/mm unit inconsistency in the run store).

Headline results (final configuration):

| metric (vs R2 reference) | value |
|---|---|
| particles / camera / frame (detected) | 292 / 267 / 290 |
| 3D points / frame | 230 |
| point precision / recall / F1 | 0.890 / 0.971 / 0.929 |
| TP position error: median / p90 / p99 / RMS | 3.1 / 13.6 / 140 µm / 0.031 mm |
| per-axis RMS error (x / y / z) | 10.7 / 7.6 / 27.8 µm |
| link recall / precision | 0.941 / 0.852 |
| trajectories | 1118 |
| batch wall time (145 frames) | ≈12 s |

---

## 1. Dataset and provenance

Case 352 of the Synthetic PIV (PIV-3D) project: simulator-rendered particle
images from three cameras, with a known 3×3×3 calibration cube and a
reference reconstruction produced by the original 3D-PTV software
(copyright: the Synthetic PIV project authors; see root `README.md`).

| item | content |
|---|---|
| frames | `img/cam{1,2,3}.10000`–`.10144` (145 × 3), 256×256 uint8 TIFF (extensionless) |
| raw source | `img352/im*.raw`: `im0000–0144` = cam1, `im1000–1144` = cam2, `im2000–2144` = cam3 frames; `im0999/1999/2999` = calibration images (pixel-verified identical to the TIFFs) |
| calibration cube | 27 points at x,y,z ∈ {−8, 0, +8} mm (`cal/target_file.txt`, generator `notebooks/cal352.m`) |
| calibration images | `cal/cam{1,2,3}.tif` + `.ori` + `.addpar` |
| reference | `ptc/ptc000–144.dat`: per particle ID, 3D [cm], 2D per camera [px], peak intensity; 185–247 particles/frame (mean 220) |

Reference particle extents: x ∈ [−13.2, 13.6], y ∈ [−12.6, 12.3],
z ∈ [−10.0, 10.2] mm. Median step 0.31 mm/frame (p99 ≈ 0.94 mm/frame,
p99 acceleration ≈ 0.55 mm/frame²). Every reference particle has a 2D
measurement in all three cameras; IDs are renumbered per frame (not
persistent), so reference trajectories were linked by mutual nearest
neighbour (tolerance 1.0 mm).

### 1.1 Two references: R1 and R2 (calibration bias in the GT)

The reference 2D coordinates are *measurements* (they match detected
centroids to a median 0.02 px). Re-triangulating them shows the reference
3D positions are consistent with the `cal_with_central_points/*.ori`
calibration (median discrepancy 0.007 mm) but offset from the
plate-calibrated frame by a near-rigid translation
**Δ = (0, 0, −0.434 mm)** (per-axis std ≤ 0.003 mm). The historical
reference therefore carries its own calibration's bias, which would
dominate any accuracy metric computed against it directly.

All scoring therefore uses two references:

- **R1** — `ptc` positions as given (historical frame).
- **R2** — the same 2D measurements re-triangulated with the plate
  calibration (`cal/*.ori`); rows whose 2D measurements are internally
  inconsistent (reprojection RMS > 1 px under the plate calibration,
  11.9 % of rows — correspondence errors in the original analysis) are
  excluded. 28 114 of 31 894 reference particles remain.

---

## 2. Migration to the openptv2 layout

Legacy `.par` sets (`parameters/`, `parametersRun1/`) were converted with
openptv2's own `ParameterManager.from_directory → to_yaml`, producing
`parameters.yaml` (from `parameters/`) and `parameters_Run1.yaml` (from
`parametersRun1/`, the set behind the 2018 results in `res/`). Both legacy
sets were completed with `man_ori.dat` and `multi_planes.par` (0 planes) so
that they convert cleanly, including `man_ori_coordinates`.

Modernisations relative to a raw conversion (matching openptv2's bundled
reference datasets): sequence bases `img/camN.` → `img/camN.%d`;
`ptv.img_name` cal-images → first-frame images; `cal_ori.fixp_name` →
`cal/target_file.txt` (copy of root `cal352.txt`, kept for the legacy sets);
explicit `pft_version.Existing_Target` (converter emits `{}`); added
`unsharp_mask` (off) and `multi_planes` (0) sections; `output.store =
res/run.zarr` (auto-added by the converter); `track.tracker = trackcorr`
(see §6.3).

Removed junk (tracked in git, recoverable): `img/cam{1,2,3}.123456789_targets`
and `…101400000_targets` (bogus frame numbers poisoning glob-sorted target
lists), stray 512×512 `img/Cam1.101000.tif`, and byte-identical duplicates
`cal/cam{1,2,3} copy.tif`. Backups (`*.bck`), the alternate calibration
directory, and `cal352 copy.txt` (a different 24-point numbering, despite
the name) were retained.

---

## 3. Calibration study

### 3.1 Candidate camera sets vs the known cube

Plate reprojection RMS (legacy plate detections, unique assignment) and
triangulation error vs nominal cube positions:

| candidate | cam1 [px] | cam2 [px] | cam3 [px] | triangulation RMS [mm] |
|---|---|---|---|---|
| `cal/*.ori` | 0.034 | 0.136 | 0.030 | **0.006** |
| `cal_with_central_points/*.ori` | 1.683 | 0.185 | 1.667 | 0.435 |
| `cal/*.ori.bck` | identical to `cal/` within 0.001 px | | | 0.006 |

![Calibration plate residuals](figures/fig1_calibration.png)

GT reprojection (median, px): `cal/` → 1.65 / 0.15 / 1.69 per camera;
central → 0.074 / 0.063 / 0.074. The two camera sets are each self-consistent
with a different dataset (plate detections vs GT 3D); §1.1/§3.2 show the
plate set is the one tied to known physical coordinates.

### 3.2 Refits, cross-validation, refractive model

Refitting each camera with `full_calibration` over all flag combinations
(none; cc; cc+xh+yh; +k1; +k1,k2,k3,p1,p2,interf) improves in-sample RMS by
at most 0.006 px (0.034→0.028, 0.136→0.131, 0.030→0.027 px) with fitted
cc = 20.0000 mm and principal point (0,0) in all cases; leave-one-out CV
RMS (0.031 / 0.148 / 0.031 px) equals the in-sample RMS. **The existing
`cal/*.ori` are already at the detection noise floor** and were adopted
unchanged. Cam2's residual (0.14 px) is set by the three axial cube points
projecting onto each other in the frontal view (25 of 27 points detected;
missing IDs 5 and 14).

Refractive model (plate RMS, cams 1/2/3): water 1/1.33/1.33 with
zero-thickness interface = 0.034/0.132/0.030 px (adopted; legacy values);
all-air = 4.26/1.53/4.22 px; water layer d = 10 mm = 3.55/1.26/3.52 px;
d = 20 mm = 3.26/1.60/3.00 px. The simulator rendered a single refractive
interface; `mmp_d = 0` is correct.

### 3.3 Automatic calibration

`openptv2.autocalibration.calibrate_dataset` (seeded from the existing
`.ori`, fresh detections) reproduces cam1 (RMS 0.0086 px) and cam3
(0.0100 px) with the full distortion flag set, converging to essentially
the `cal/` parameters — an independent confirmation. It fails on cam2
(RMS 2.42 px): the particle detector merges the axial overlapping dots.
**OpenPTV2 issue:** plate detection for overlapping frontal dots.

---

## 4. Final pipeline configuration

`parameters_Run1.yaml` at the repository root (YAML is the source of truth;
legacy `.par` sets retained as record). Values differing from the legacy
conversion are marked ★.

| section | parameter | value |
|---|---|---|
| ptv | num_cams / imx×imy / pix | 3 / 256×256 / 0.01 mm |
| ptv | mmp n1/n2/n3/d | 1.0 / 1.33 / 1.33 / 0.0 |
| ptv | hp_flag / tiff_flag / splitter | false / true / false |
| criteria | volume X / Z | ±10 mm / ±10 mm (soft — see §5.2) |
| criteria | cn, cnx, cny / corrmin | 0.1 / 33 |
| criteria | eps0 | **0.005** ★ (legacy 0.02) |
| targ_rec | gvthres | **[3, 3, 3, −999]** ★ (legacy 10; 4th = no 4th camera) |
| targ_rec | disco / nnmin–nnmax / nx,ny / sumg_min / cr_sz | 50 / 3–100 / 2–20 / 100 / 8 |
| detect_plate | gvth (×4) / sum_grey / size_cross | 12 / 15 / 2 |
| track | tracker | **trackcorr** ★ (see §6.3) |
| track | dvx,dvy,dvz bounds | ±1.8 mm/frame |
| track | angle / dacc / flagNewParticles | 100° / 0.4 / true |
| sequence | frames | 10000–10144 (145) |
| output | store | `res/run.zarr` |

Run: `openptv2-batch parameters_Run1.yaml 10000 10144` (≈12 s), or
`openptv preview parameters_Run1.yaml --frames 5` for a staged preview.

---

## 5. Parameter sweeps

29 full-sequence variants (145 frames each) plus a detection-only sweep;
full table in Appendix A (`benchmark/results/variants.jsonl`).

![Variant sweep](figures/fig2_variants.png)

### 5.1 Detection (vs reference 2D, 20 frames)

Legacy settings: P = 0.805, R = 0.957, F1 = 0.874, median centroid error
0.019 px. Grey threshold 5–25, `sumg_min` 50–200 and `cr_sz` 2–8 change F1
by ≤0.006; `disco` 50→200 is harmful (F1 0.761). Apparent false positives
(≈55/camera/frame) are dominated by real particles absent from the
reference (§7), so detection precision against R1/R2 is a lower bound.

### 5.2 Correspondence

- **eps0 is the dominant knob:** 0.1 → 0.02 → 0.005 gives F1 0.886 → 0.916
  → 0.923 (at legacy detection); 0.002 over-tightens (recall 0.957).
- **Detection threshold** 10 → 3 (at eps0 = 0.005): recall 0.961 → 0.971.
- **Volume bounds have no measurable effect** (±10 mm legacy vs ±14/±11 mm
  expanded: ΔF1 ≤ 0.001) although 13 % of reference particles lie outside
  the legacy box in x. In openptv2 the criteria volume does not hard-clip
  acceptance as the legacy semantics suggest. **OpenPTV2 issue (documentation/semantics).**
- `cn/cnx/cny` 0.1 → 0.02: no effect (ΔF1 ≤ 0.001).
- Triangulation `lsq` vs `weighted`, and merged-blob re-estimation
  (`shared_pass`): median TP error 3.8 → 3.1 µm, F1 unchanged.

### 5.3 Tracking

| tracker | link recall | link precision | notes |
|---|---|---|---|
| **trackcorr** (adopted) | **0.941** | 0.852 | legacy-faithful 2D-search tracker |
| fast_3d | 0.936 | 0.835 | same points, slightly worse links |
| two_phase (default gates) | 0.847 | 0.882 | after bug fix (§9) |
| two_phase, q-gates off | 0.877 | 0.871 | |
| two_phase, q off + holistic ×1 | 0.891 | 0.846 | |

Search box ±1.8 → ±1.2 mm/frame and `dacc` 0.2–0.8 change link recall by
≤0.009 (legacy box ≈ 2× the p99 reference step). Disabling trajectory
post-processing costs 1.8 pts of link recall (0.941 → 0.923).

---

## 6. Final results

### 6.1 Points and positions

| reference | P | R | F1 | TP RMS [mm] | TP median [mm] |
|---|---|---|---|---|---|
| R2 (re-triangulated) | 0.890 | 0.971 | **0.929** | 0.031 | 0.003 |
| R1 (as published) | 0.889 | 0.905 | 0.897 | 0.431 | 0.432 |

The R1 RMS is the reference-frame offset of §1.1, not pipeline error.
Per-axis TP RMS vs R2: x 10.7 µm, y 7.6 µm, z 27.8 µm (depth weakest, as
expected from the geometry). TP error percentiles: median 3.1 µm, p90
13.6 µm, p99 140 µm — the tail is overlap-biased centroids (§7).

### 6.2 Historical baseline

The preserved 2018 pyptv/OpenPTV run (`res/ptv_is.*`, legacy parameters,
plate calibration) scored against the same references: vs R2
P = 0.794, R = 0.974, F1 = 0.875, RMS 0.035 mm; vs R1 F1 = 0.886.
openptv2-final improves precision (+0.096) and F1 (+0.054) at equal recall
and position quality.

### 6.3 Trajectories

1118 sealed trajectories (28 963 rows). Link recall 0.941 / precision
0.852 against NN-linked R2 trajectories (24 495 links). Visual comparison
(dashed GT vs solid measurement, colour = speed):
`benchmark/trajectories_flowtracks.png` (postptv/flowtracks rendering) and
`benchmark/trajectories_3d.html` (interactive).

![Trajectories: GT dashed vs measurement solid](trajectories_flowtracks.png)

---

## 7. Error budget

![Error budget](figures/fig3_error_budget.png)

**False negatives** (818 of 28 114 R2 particles, 2.9 %): detected in
3 cameras but correspondence-rejected 488 (60 %); detected in exactly
2 cameras 166 (20 % — no 3-view point is formed); detected in ≤1 camera
164 (20 % — merged/dim blobs). Misses are not edge-driven
(|x| > 10 mm fraction 10 % vs 12 % population).

**False positives** (3 369): ≈1000 (30 %) reconstruct reference particles
excluded from R2 as internally inconsistent — i.e. correct points the
reference cannot credit; ≈1900 (57 %) consistent with the chance-alignment
ghost rate from a shuffled-camera control (**13.3 points/frame** with
cam2/cam3 shifted by +37/+71 frames — all ghosts by construction, at tuned
settings); remainder ≈15 % are real particles absent from the historical
reference (the simulator rendered ≈280 particles/camera/frame vs ≈220 in
GT). Track-length filtering does not improve F1 at any threshold
(precision 0.911 → 0.932 from L≥1 to L≥30 is bought with recall
0.940 → 0.586).

**Position errors** are dominated by the overlap tail (p99/median ≈ 45×):
isolated-particle reconstructions agree with R2 to ~3 µm (centroid
agreement 0.02 px); overlapping pairs bias centroids in ≥1 view.

![Frame reconstruction and error distribution](figures/fig4_frame_and_err.png)

---

## 8. Second-round (STB-style) experiments

Three one-round variants were implemented on top of round 1 and scored
identically. **None improves F1; the tuned round-1 configuration is
therefore retained as final.**

1. **Leftover-detection re-matching** (remove detections used by round-1
   correspondences, re-match): recovered **0** points at eps0 = 0.005.
   Ceiling analysis: only 70 of 818 misses retain detections in all
   3 cameras after removal (the rest were "stolen" by neighbouring
   points); 434 have exactly 2.
2. **Prediction shake** (interpolate/extrapolate round-1 tracks into gap
   frames, search leftover detections, triangulate ≥2 views): interior
   gaps + tight gates (0.15 mm / 0.5 px) accepted 725 points of which
   133 true (18 %); merged F1 0.922, link recall 0.949. Two-view
   triangulations are too uncertain along the ray bisector to gate by
   prediction alone at this detection density.
3. **Image subtraction + blind re-match + shake**: empirical-template
   subtraction (blobs are not pure Gaussians: best-fit RMS 7 % of peak;
   median aligned templates per size class), re-detection (158/frame vs
   735 with Gaussian subtraction), blind correspondence recovered
   209 TP / 230 FP; merged (with shake): P = 0.868, R = 0.983,
   **F1 = 0.922**, link recall 0.953. Recall and link recall improve
   ~+1 pt at a larger precision cost.

A full STB iteration (render–subtract–shake with intensity-correlation
verification and joint re-triangulation, iterated) remains the only
identified route past F1 ≈ 0.93 on this case; expected ceiling from the
FN attribution is ≈ +0.01 F1. Code: `benchmark/round2*.py`.

---

## 9. OpenPTV2 issues found

1. **`two_phase` tracker crashes on 3-camera rigs** (fixed locally for
   benchmarking, patch saved at `benchmark/results/two_phase_3cam_fix.patch`
   for upstreaming; the openptv2 checkout was left unmodified):
   `track_store` inferred `num_cams` from the correspondences array width,
   which is padded to 4 camera columns in the store even for 3-camera
   runs → `seen0 has shape (232, 4), expected (232, 3)`. Fix: prefer
   `len(cals)`; slice `seen_mask` to `num_cams`. With the fix,
   `two_phase` trails `trackcorr` on this dataset (§5.3) even with its
   point-quality gates disabled.
2. **Store unit inconsistency:** `trajectories.pos` is in metres while
   `correspondences` are in mm (attrs record `pos_units='m'`,
   `length_scale='mm x 0.001 -> m'`); trajectory velocities are recorded
   as *"unfilled at seal (zeros)"*. Cross-group joins silently corrupt
   positions by 1000× if units are not checked (hit during this study).
3. **Autocalibration merges overlapping plate dots** on the frontal
   camera (§3.3).
4. **Criteria volume semantics:** the legacy ±10 mm box does not clip
   correspondences in openptv2 (§5.2) — either document or fix.
5. Minor: residual/target arrays written by hand must be y-sorted or
   `trackcorr`'s 2D search silently finds no links (met during §8);
   batch correspondence can emit non-finite points for degenerate
   residual triples (scorer hardened in `benchmark/common.py`).
6. **Dataset defect found via the GUI:** the legacy manual-orientation
   seed IDs `man_ori.nr = [10, 24, 26, 7]` did not match the recorded
   seed clicks (which are plate IDs [1, 3, 25, 27] in all cameras,
   verified by projection with the plate calibration). GUI manual
   calibration therefore fitted scrambled correspondences and produced
   cameras with zero correspondences. Fixed to `[1, 3, 25, 27]` in both
   YAMLs and `.par` sets; click-seeded refit then reproduces the
   committed calibration (RMS 0.028/0.131/0.027 px).

Strengths exercised: faithful `.par`→YAML conversion (the 2018 run's
parameters reproduce its results when re-scored); YAML as single source
of truth with full-schema validation on load; `openptv preview` stage
caching; stage-separated batch modes (`detect/match/tracking`) that made
29 controlled variants and the round-2 experiments affordable
(~12–15 s per full run); the self-describing run store
(targets/correspondences/linkage/trajectories in one artifact, here
11 MB for 145 frames).

---

## 10. Limitations

- R2 is derived from the same 2D measurements as R1; absolute accuracy
  vs simulator truth is bounded by the plate fit (0.006 mm) and centroid
  propagation, not by the 3 µm median agreement with R2.
- The reference is incomplete (≈220 of ≈280 rendered particles/camera/
  frame; 11.9 % of rows internally inconsistent), capping measurable
  precision for any pipeline — differences of ≲0.01 F1 between variants
  should not be over-interpreted.
- Absolute accuracies are best-case: the simulator has no lens
  distortion, sensor noise, vibration, or illumination variation.
- `two_phase` was benchmarked with a local patch (§9.1); upstream
  behaviour may differ once merged.

## 11. Reproducibility

```bash
# final run (this report's headline numbers)
openptv2-batch parameters_Run1.yaml 10000 10144        # -> res/run.zarr
openptv preview parameters_Run1.yaml --frames 5        # staged preview

# benchmark suite (from repo root, openptv2 venv python)
../openptv2/.venv/bin/python benchmark/calibration_eval.py
../openptv2/.venv/bin/python benchmark/detection_sweep.py 145
../openptv2/.venv/bin/python benchmark/run_variant.py <name> cal '<overrides json>'
../openptv2/.venv/bin/python benchmark/analysis_final.py
../openptv2/.venv/bin/python benchmark/round2_image.py 0.005
../postptv/.venv/bin/python benchmark/make_trajectory_plot_flowtracks.py
```

Key scripts: `benchmark/common.py` (GT loading, R2 construction, matching),
`calibration_eval.py`, `calibration_fresh.py`, `calibration_refit.py`,
`detection_sweep.py`, `run_variant.py` (+ `results/variants.jsonl`),
`analysis_final.py`, `round2.py`, `round2_predict.py`, `round2_image.py`,
`make_figures.py`, `make_trajectory_plot.py`,
`make_trajectory_plot_flowtracks.py`. Raw per-variant metrics:
`benchmark/results/variants.jsonl`; error budget: `results/analysis.json`;
round-2 details: `results/r2*.json`; figures: `benchmark/figures/`.

## Appendix A. All variants (vs R2)

| variant | R2 P | R2 R | R2 F1 | R2 rms [mm] | link R | link P |
|---|---|---|---|---|---|---|
| v0_legacy_cal | 0.873 | 0.964 | 0.916 | 0.033 | 0.932 | 0.851 |
| v1_vol | 0.871 | 0.963 | 0.915 | 0.034 | 0.930 | 0.851 |
| v2_vol_eps05 | 0.847 | 0.962 | 0.901 | 0.034 | 0.927 | 0.847 |
| v3_vol_eps01 | 0.822 | 0.961 | 0.886 | 0.035 | 0.924 | 0.844 |
| v4_vol_cn002 | 0.871 | 0.963 | 0.915 | 0.034 | 0.930 | 0.851 |
| v5_vol_eps05_cn002 | 0.847 | 0.962 | 0.901 | 0.034 | 0.927 | 0.847 |
| v6_central_legacy | 0.865 | 0.951 | 0.906 | 0.432 | 0.912 | 0.842 |
| v7_eps001 | 0.884 | 0.964 | 0.922 | 0.033 | 0.932 | 0.852 |
| v8_eps0005 | 0.889 | 0.961 | 0.923 | 0.032 | 0.931 | 0.849 |
| v9_gvth5 | 0.874 | 0.972 | 0.920 | 0.032 | 0.940 | 0.852 |
| v10_fast3d | 0.873 | 0.964 | 0.916 | 0.033 | 0.936 | 0.835 |
| v11_dv12 | 0.873 | 0.964 | 0.916 | 0.033 | 0.932 | 0.853 |
| v12_dacc08 | 0.872 | 0.964 | 0.916 | 0.033 | 0.934 | 0.847 |
| v13_dacc02 | 0.873 | 0.964 | 0.916 | 0.033 | 0.925 | 0.854 |
| v14_gvth5_eps0005 | 0.890 | 0.968 | 0.927 | 0.031 | 0.938 | 0.851 |
| v15_gvth5_eps0002 | 0.891 | 0.957 | 0.923 | 0.031 | 0.931 | 0.840 |
| v16_gvth3_eps0005 | 0.890 | 0.971 | 0.929 | 0.031 | 0.941 | 0.852 |
| v17_v14_cn005 | 0.890 | 0.968 | 0.927 | 0.031 | 0.938 | 0.851 |
| v18_sharedpass | 0.889 | 0.971 | 0.929 | 0.031 | 0.942 | 0.851 |
| v19_weighted | 0.890 | 0.971 | 0.929 | 0.031 | 0.941 | 0.852 |
| v20_nopostproc | 0.890 | 0.971 | 0.929 | 0.031 | 0.923 | 0.856 |
| v21_twophase | 0.898 | 0.952 | 0.924 | 0.030 | 0.847 | 0.882 |
| v22_twophase_holistic | 0.888 | 0.954 | 0.920 | 0.034 | 0.862 | 0.862 |
| v23_twophase_noq | 0.898 | 0.952 | 0.924 | 0.030 | 0.877 | 0.871 |
| v24_twophase_noq_hol | 0.883 | 0.954 | 0.917 | 0.033 | 0.891 | 0.846 |
| r2_eps0p005_merged | 0.890 | 0.971 | 0.929 | 0.031 | 0.941 | 0.852 |
| r2_predict_merged | 0.848 | 0.979 | 0.908 | 0.032 | 0.953 | 0.810 |
| r2_predict_interior | 0.874 | 0.976 | 0.922 | 0.031 | 0.949 | 0.829 |
| r2img_eps0p005_merged | 0.868 | 0.983 | 0.922 | 0.032 | 0.953 | 0.826 |

## Appendix B. File inventory (openptv2-relevant)

| path | role |
|---|---|
| `parameters_Run1.yaml` | final tuned configuration (source of truth) |
| `parameters.yaml` | faithful legacy conversion of `parameters/` |
| `parameters/`, `parametersRun1/` | legacy `.par` sets (+ `man_ori.dat`, `multi_planes.par` added) |
| `cal/` | plate images + adopted `.ori`/`.addpar`; `target_file.txt` (27-pt cube) |
| `cal_with_central_points/` | alternate calibration (the GT's frame); not used by final config |
| `img/cam{1,2,3}.10000–10144` | sequence images; `img352/*.raw` originals |
| `res/run.zarr` | final run output (targets, correspondences, trajectories) |
| `res/ptv_is.*`, `ptc/` | historical results / reference reconstruction |
| `benchmark/` | this study's scripts, results, figures, manuscript draft |
