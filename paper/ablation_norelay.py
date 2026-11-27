"""Ablation: remove the independent motor-relay CT path (PUMP1, COMP1) and re-run SANAD.

Run from the repository root:  PYTHONPATH=src python paper/ablation_norelay.py
Builds data/generated/abl_norelay from data/generated/main (relay current blanked, relay CT
removed from equipment/sensor metadata), runs the unchanged pipeline, writes
reports/abl_norelay/metrics.{json,md}. The only patch: the R6 calibration fit falls back to
(0, 0) when the relay-driven thermal model has no finite values (otherwise np.polyfit fails).
"""
import shutil, sys
from pathlib import Path
import numpy as np, pandas as pd
from sanad.config import load_config, generated_dir, repo_path
from sanad import io
from sanad.physics import relations as rl

cfg = load_config()
src = generated_dir(cfg)
cfg["run_id"] = "abl_norelay"
dst = generated_dir(cfg)
if dst.exists():
    shutil.rmtree(dst)
shutil.copytree(src, dst)
m = io.read_measurements(dst)
m["i_relay_a"] = np.nan
for p in dst.glob("measurements.csv*"):
    p.unlink()
io.write_csv(m, dst / "measurements.csv", compress=True)
eq = io.read_csv(dst / "equipment.csv")
eq["applicable_columns"] = eq["applicable_columns"].map(lambda s: ";".join(c for c in s.split(";") if c != "i_relay_a"))
io.write_csv(eq, dst / "equipment.csv")
se = io.read_csv(dst / "sensors.csv")
io.write_csv(se[se.path != "RELAY_CT"], dst / "sensors.csv")

_orig_polyfit = np.polyfit
def _safe_polyfit(x, y, deg, *a, **k):
    if len(np.asarray(x)) == 0:
        return np.zeros(deg + 1)
    return _orig_polyfit(x, y, deg, *a, **k)
rl.np.polyfit = _safe_polyfit  # only affects the empty R6 fit

from sanad.pipeline import run_pipeline
from sanad.evaluate.report import evaluate_run
run_pipeline(cfg)
out = repo_path("reports") / "abl_norelay"
evaluate_run(cfg, out)
print("wrote", out)
