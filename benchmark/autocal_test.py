"""Run openptv2 autocalibration (write=False) on the symlink farm and
compare fitted cameras with the existing .ori sets."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FARM = ROOT / "benchmark" / "runs" / "autocal_tmp"
sys.path.insert(0, str(ROOT / "benchmark"))

from openptv2.autocalibration import calibrate_dataset, cross_camera_rcm  # noqa: E402
from openptv2.calibration import Calibration  # noqa: E402


def show(cal):
    if cal is None:
        return "None"
    pp = cal.get_primary_point()
    try:
        cc = cal.int_par.cc
    except Exception:
        cc = float("nan")
    return (f"pos={np.round(cal.get_pos(),3)} ang={np.round(cal.get_angles(),6)} "
            f"cc={cc:.4f} pp=({pp[0]:.3f},{pp[1]:.3f})")


if __name__ == "__main__":
    results = calibrate_dataset(
        FARM, write=False, overlays=True,
        outdir=ROOT / "benchmark" / "results" / "autocal_overlays",
    )
    for r in results:
        print(f"cam{r.cam+1}: matched={r.matched}/{r.nfix} rms={r.rms:.4f}px "
              f"flags={r.flags} err={r.error}")
        print("  fitted:", show(r.cal))
        old = Calibration()
        old.from_file(str(ROOT / f"cal/cam{r.cam+1}.tif.ori"),
                      str(ROOT / f"cal/cam{r.cam+1}.tif.addpar"))
        print("  cal/  :", show(old))
        cen = Calibration()
        cen.from_file(str(ROOT / f"cal_with_central_points/cam{r.cam+1}.tif.ori"),
                      str(ROOT / f"cal_with_central_points/cam{r.cam+1}.tif.addpar"))
        print("  centr :", show(cen))
    print("cross-camera RCM:", cross_camera_rcm(results, None))
