# openptv_test_case_352
This is my personal attempt to test OpenPTV software performance on the case 352 from the www.piv.jp

Working folder for test case #352 from the www.piv.jp analysed long time ago on a 3D-PTV software (C/Tcl-Tk version) by Alex Liberzon. The synthetic data belongs to the authors of the Synthetic PIV project.

![img_352](im352.jpg)

A copy of the raw data is available from the Google Drive folder https://drive.google.com/open?id=0B48pBs4OPhMOclNROUttTnRjSGc

Please respect the copyright of the original authors:

https://web.archive.org/web/20161028235456/http://piv.jp/image3d/image-e.html


### The result is in the Jupyter notebook

https://github.com/alexlib/openptv_test_case_352/blob/master/notebooks/ptv_is_case352.ipynb

## OpenPTV2 layout (updated)

The dataset now also complies with [openptv2](https://github.com/alexlib/openptv2)
(the YAML-driven layout of its `test_data/burgers` / `test_data/test_cavity`
reference datasets). The legacy `.par` sets remain as the record the YAMLs were
converted from; in openptv2 the YAML is the source of truth.

| Path | Contents |
|---|---|
| `parameters_Run1.yaml` | **Primary run.** Converted from `parametersRun1/` with openptv2's `ParameterManager` (the set actually used for the 2018 run in `res/`). |
| `parameters.yaml` | Same, converted from `parameters/` (differs only in `targ_rec.gvthres[3]`: `10` vs the `-999` "no 4th camera" sentinel). |
| `parameters/`, `parametersRun1/` | Legacy `.par` sets, completed with `man_ori.dat` and `multi_planes.par` (0 planes) so they convert cleanly. |
| `img/cam{1,2,3}.10000`–`.10144` | 145 frames × 3 cameras, 256×256 TIFF (extensionless names with `%d` sequence bases). `*_targets` are the legacy detection lists. |
| `img352/im*.raw` | Original raw frames. Mapping (pixel-verified): `im0000–0144` = cam1 frames 10000–10144, `im1000–1144` = cam2, `im2000–2144` = cam3, and `im0999/im1999/im2999` = the three calibration images in `cal/`. |
| `cal/cam{1,2,3}.tif` + `.ori` + `.addpar` | Calibration images and the fitted orientations used by the YAMLs. `cal/target_file.txt` is the 27-point plate file (mm, ±8 grid) — a copy of the root `cal352.txt`, which the legacy `.par` sets and `notebooks/cal352.m` still reference. |
| `cal_with_central_points/` | Alternate calibration fit (non-zero principal points). Not what the YAMLs point at; kept for comparison. |
| `res/`, `ptc/` | Legacy (2018/pyptv) results: `ptv_is.*` trajectories, `rt_is.*`, `added.*`, `ptc*.dat`. New openptv2 runs write `res/run.zarr` instead (git-ignored). |
| `safety_*.ori/.addpar`, `raw*.ori`, `addpar.raw` | Earlier calibration copies kept at the root (as in the openptv2 reference datasets). `safety_0–2` match `cal/*.ori`; `safety_3` matches `cal_with_central_points/cam3`. |
| `cal352 copy.txt` | **Not** a copy of `cal352.txt`: an alternate 24-point numbering of the same plate. Kept as-is. |
| `notebooks/` | Legacy analysis (`ptv_is_case352.ipynb`, OpenPTV→PTC conversion). |

Conversion changes relative to a raw `.par` → YAML dump (all matching the
openptv2 reference datasets):

- `sequence.base_name`: `img/cam1.` → `img/cam1.%d` (same for cam2/cam3)
- `ptv.img_name`: calibration images → first-frame images `img/cam{1,2,3}.10000`
- `cal_ori.fixp_name`: `cal352.txt` → `cal/target_file.txt`
- `pft_version` emitted empty by the converter → explicit `Existing_Target: 0`;
  added `unsharp_mask` (off) and `multi_planes` (0 planes) sections
- `track.tracker: trackcorr` — the faithful port of the legacy tracker this
  dataset was originally processed with. openptv2's default `two_phase`
  tracker currently cannot run 3-camera data (it infers the camera count from
  the 4-column padded correspondences store: `seen0 has shape (232, 4),
  expected (232, 3)`); switch back to `two_phase` once that is fixed upstream.

Removed junk (all tracked, recoverable from git history):
`img/cam{1,2,3}.123456789_targets` and `img/cam{1,2,3}.101400000_targets`
(bogus frame numbers that poison glob-sorted target lists),
`img/Cam1.101000.tif` (stray 512×512 image outside the sequence), and
`cal/cam{1,2,3} copy.tif` (byte-identical duplicates of `cal/cam{1,2,3}.tif`;
the space-bearing names also break glob/shell handling). The `*.ori.bck` /
`*.addpar.bck` backups were kept — the openptv2 reference datasets keep theirs.

### Running with openptv2

From this folder (openptv2 installed, e.g. `pip install openptv2`, or from a
sibling `../openptv2` checkout with `uv run`):

```bash
# GUI
openptv2-gui -w .

# Preview a few frames (detection → correspondence → tracking, isolated in .preview/)
openptv preview parameters_Run1.yaml --frames 5

# Full batch: frames 10000–10144 → res/run.zarr
openptv2-batch parameters_Run1.yaml 10000 10144
```

### Verification (2026-12-08, openptv2 0.6.2.dev72)

- Both YAMLs pass `ParameterManager.from_yaml` (full `AllParams` validation, 3 cameras).
- `openptv preview parameters_Run1.yaml --frames 5` (frames 10000–10004):
  292 / 267 / 290 particles per camera, 230 3D points/frame, 86 % of points
  continue into the next frame, median step 0.36 mm/frame.
- Frame 10000: 220 of 232 reconstructed points lie within 0.05 mm of the
  legacy `res/rt_is.10000` result (247 points) — the `.ori` calibrations are
  interpreted identically.

## Benchmark study (calibration, batch processing, ground-truth comparison)

`benchmark/` contains the stage-by-stage evaluation against the historical
reference reconstruction in `ptc/` (and a re-triangulated version of it —
the published 3D positions carry a 0.434 mm calibration offset, see
`benchmark/MANUSCRIPT_DRAFT.md`):

- `calibration_eval.py` / `calibration_fresh.py` / `calibration_refit.py` —
  candidate `.ori` sets vs the known 27-point cube; conclusion: `cal/*.ori`
  is already at the noise floor (0.03–0.14 px), refits gain nothing.
- `detection_sweep.py` — detection thresholds vs reference 2D measurements.
- `run_variant.py` — full batch variants (farms in `benchmark/runs/`,
  metrics in `benchmark/results/variants.jsonl`); `analysis_final.py` —
  error budget (FN attribution, FP decomposition incl. a shuffled-camera
  ghost control at 13.3 ghosts/frame).
- Best configuration (in `parameters_Run1.yaml`): `gvthres = 3`,
  `criteria.eps0 = 0.005`, tracker `trackcorr` → vs re-triangulated
  reference: P = 0.890, R = 0.971, F1 = 0.929, median position error
  3 µm (RMS 0.031 mm), link recall 0.941. Full run: `res/run.zarr`.
- `MANUSCRIPT_DRAFT.md` — working draft of the benchmark manuscript
  (pros/cons of openptv2 on this case), figures in `benchmark/figures/`.
- `REPORT.md` / `REPORT.html` — the full benchmark report (calibration
  study, sweeps, error budget, round-2 experiments, openptv2 issues).

Known openptv2 issues hit during the study (patches/notes in
`benchmark/results/`): `two_phase` tracking fails on 3-camera datasets
(`two_phase_3cam_fix.patch`), and `trajectories.pos` in the run store is
in metres while `correspondences` are in mm.
