"""Extra numbers for the IEEE paper, computed from the committed `main` run.

Run from the repository root:  PYTHONPATH=src python paper/paper_analysis.py
Prints JSON. Uses only repository functions + outputs of `cli run` / `cli evaluate`.
"""
import json, sys
import numpy as np, pandas as pd
from sanad.config import load_config, processed_dir
from sanad import io
from sanad.evaluate.report import _load
from sanad.confidence.calibration import expected_calibration_error
from sanad.audit.log import read_entries, verify_chain

cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
cases, events = _load(cfg)
out = {}
for blk in ("val", "test"):
    c = cases[cases.block == blk].copy()
    c["correct"] = (c.leading_class == c.truth_class).astype(float)
    dec = c[c.verdict != "UNCERTAIN"]
    unc = c[c.verdict == "UNCERTAIN"]
    out[blk] = {
        "n_cases": int(len(c)), "n_decided": int(len(dec)), "n_uncertain": int(len(unc)),
        "leading_acc_all": round(float(c.correct.mean()), 4),
        "acc_decided": round(float(dec.correct.mean()), 4) if len(dec) else None,
        "leading_acc_uncertain": round(float(unc.correct.mean()), 4) if len(unc) else None,
        "ece_raw": round(expected_calibration_error(c.raw_conf, c.correct), 4),
        "ece_cal": round(expected_calibration_error(c.confidence, c.correct), 4),
        "mean_conf_decided": round(float(dec.confidence.mean()), 4) if len(dec) else None,
        "tiers": c.tier.value_counts().to_dict(),
        "abstain_reasons": pd.Series([r for x in unc.abstain_reasons for r in json.loads(x)]).value_counts().to_dict() if len(unc) else {},
        "uncertain_by_truth": unc.truth_class.value_counts().to_dict(),
    }
# trusted-stream labels on the test block
ts = io.read_csv(processed_dir(cfg) / "trusted_stream.csv.gz")
ts["timestamp_gw_utc"] = pd.to_datetime(ts["timestamp_gw_utc"], utc=True)
from sanad.config import block_of
ts["block"] = block_of(cfg, ts["timestamp_gw_utc"]).to_numpy()
trust_cols = [c for c in ts.columns if c.startswith("trust_")]
t = ts[ts.block == "test"]
vals = pd.concat([t[c] for c in trust_cols])
out["trusted_stream_test"] = {"columns": trust_cols, "label_share": (vals.value_counts(normalize=True).round(5)).to_dict(),
                              "n_values": int(vals.notna().sum())}
# audit chain
log = processed_dir(cfg) / cfg["audit"]["log_name"]
ent = read_entries(log)
ok, bad, msg = verify_chain(ent)
tam = [dict(e) for e in ent]
tam[10] = dict(tam[10]); tam[10]["payload"] = dict(tam[10]["payload"]); tam[10]["payload"]["verdict"] = "GRID_EVENT"
ok2, bad2, msg2 = verify_chain(tam)
out["audit"] = {"entries": len(ent), "verify": [ok, msg], "tamper_entry_10": [ok2, bad2, msg2]}
out["latency"] = io.read_json(processed_dir(cfg) / "latency.json")
print(json.dumps(out, indent=1, default=str))
