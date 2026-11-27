"""Emit the pgfplots data table for the CT-drift figure (15-min grid) from the committed demo outputs.

Run from the repository root:  python paper/figure_data_tex.py . > paper/ctdrift_15min.dat
"""
import json, sys
import numpy as np, pandas as pd
REPO = sys.argv[1]
d = f"{REPO}/data/processed/demo_scenario"
fp = pd.read_csv(f"{d}/fingerprint.csv.gz", comment="#", parse_dates=["timestamp_utc"])
ct = pd.read_csv(f"{d}/controllers.csv", comment="#", parse_dates=["timestamp_gw_utc"])
sc = json.load(open(f"{d}/scenario.json")); st = sc["steps"][2]
t0, t1 = pd.Timestamp(st["t0"]), pd.Timestamp(st["t1"])
c = ct[(ct.timestamp_gw_utc >= t0) & (ct.timestamp_gw_utc < t1)].set_index("timestamp_gw_utc")
sm = lambda s: s.rolling(15, center=True, min_periods=5).median()
run = c.pump_true_a > 5
df = pd.DataFrame({
    "en": sm((100 * (c.pump_reading_naive_a / c.pump_true_a - 1)).where(run)),
    "ep": sm((100 * (c.pump_reading_protected_a / c.pump_true_a - 1)).where(run)),
    "tn": sm(c.true_total_naive_a), "tp": sm(c.true_total_protected_a)})
f = fp[(fp.equipment_id == "PUMP1") & (fp.timestamp_utc >= t0) & (fp.timestamp_utc < t1)].set_index("timestamp_utc")["R3"]
grid = pd.date_range(t0, t1, freq="15min", inclusive="left")
out = df.reindex(grid)
out["r3"] = f.sort_index().reindex(grid, method="nearest", tolerance=pd.Timedelta("3min"))
out.insert(0, "t", (grid - t0).total_seconds() / 3600)
fmt = lambda v, n: "nan" if pd.isna(v) else f"{v:.{n}f}"
print("t en ep r3 tn tp")
for _, r in out.iterrows():
    print(fmt(r.t, 2), fmt(r.en, 2), fmt(r.ep, 2), fmt(r.r3, 1), fmt(r.tn, 1), fmt(r.tp, 1))
