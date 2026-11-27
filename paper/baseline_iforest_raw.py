"""Baseline: Isolation Forest on raw measurements (no physics relations, no diagnosis).

Run from the repository root:  PYTHONPATH=src python paper/baseline_iforest_raw.py
Same data, split, start/stop/maintenance suppression, IForest settings and threshold rule
as SANAD's own IForest (0.05 % quantile of normal-block scores minus 0.02); a minute is
flagged when the score is below threshold for >= 3 consecutive minutes; flags are merged
into cases across gaps <= 15 min. Cases are matched to events with SANAD's own matcher.
The baseline outputs no class, so only detection and false positives are scored.
"""
import json
import numpy as np, pandas as pd
from sklearn.ensemble import IsolationForest
from sanad.config import load_config, generated_dir, block_of
from sanad import io
from sanad.physics.relations import split_by_equipment
from sanad.detect.detector import context_ok, _min_len
from sanad.diagnose.episodes import runs
from sanad.evaluate.matching import match_cases
from sanad.evaluate.metrics import event_table
from sanad.evaluate.report import usable_bounds

cfg = load_config()
g = generated_dir(cfg)
meas = io.read_measurements(g)
eqt = io.read_csv(g / "equipment.csv").set_index("equipment_id")
ts, frames = split_by_equipment(meas)
blk = block_of(cfg, pd.Series(ts)).to_numpy()
p = cfg["detection"]["iforest"]
rows = []
QS = [0.0005, 0.001, 0.005, 0.01, 0.02, 0.05]
for eq, d in frames.items():
    cols = [c for c in eqt.loc[eq, "applicable_columns"].split(";") if c != "kwh_register"]
    X = d[cols].astype(float).copy()
    X["dkwh"] = d["kwh_register"].diff()
    nan_frac = X.isna().mean(axis=1)
    ctx = context_ok(d)
    fit = (blk == "normal") & ctx & (d["comm_status"] != "LOST").to_numpy()
    med = X[fit].median(); mad = (X[fit] - med).abs().median() * 1.4826 + 1e-9
    Z = ((X - med) / mad).clip(-50, 50).fillna(0.0)
    Z["nan_frac"] = nan_frac
    m = IsolationForest(n_estimators=p["n_estimators"], max_samples=p["max_samples"],
                        random_state=int(cfg["seed"]) % (2**31), n_jobs=1).fit(Z[fit])
    s_fit = m.score_samples(Z[fit])
    s_all = m.score_samples(Z)
    for q in QS:
        th = float(np.quantile(s_fit, q)) - (p["ood_margin"] if q == QS[0] else 0.0)
        flag = _min_len((s_all < th) & ctx, 3)
        for k0, k1 in runs(flag, merge_gap=15, min_len=1):
            rows.append({"q": q, "case_id": f"B{len(rows)+1:05d}", "equipment_id": eq, "kind": "equipment",
                         "start_utc": ts[k0], "end_utc": ts[k1 - 1] + pd.Timedelta(minutes=1),
                         "leading_class": "UNKNOWN", "verdict": "UNKNOWN", "block": blk[k0]})
allcases = pd.DataFrame(rows)
events = io.read_events(g)
events["block"] = events.params_json.map(lambda s: json.loads(s).get("block", ""))
bounds = usable_bounds(cfg)
res = {}
for q in QS:
  cases = match_cases(allcases[allcases.q == q].reset_index(drop=True), events)
  out = {}
  for b in ("test",):
    c, e = cases[cases.block == b], events[events.block == b]
    et = event_table(c, e)
    days = (bounds[b][1] - bounds[b][0]).total_seconds() / 86400
    fp = c[c.truth_label.isin(["", "NORMAL_START"])]
    out[b] = {"cases": int(len(c)), "events": int(len(et)), "detected": int(et.detected.sum()),
              "detection_rate": round(float(et.detected.mean()), 4), "fp_cases": int(len(fp)),
              "fp_per_day": round(len(fp) / days, 3),
              "detected_by_label": et.groupby("label").detected.sum().astype(int).to_dict()}
  res[q] = out
print(json.dumps(res, indent=1))
