# Paper analyses (IEEE paper, TSYP14 EnergyMind Tunisia)

Scripts that reproduce the numbers and figures of the IEEE conference paper that are
not already in `reports/metrics.md`. The paper itself (official IEEE conference template)
is kept in the team's Overleaf project "SANAD-Gabes IEEE Paper (TSYP14 EnergyMind)".

Run from the repository root after `pip install -r requirements.txt && pip install -e .`
(`PYTHONPATH=src` is only needed if the package is not installed).

```bash
python -m sanad.cli generate && python -m sanad.cli run && python -m sanad.cli evaluate && python -m sanad.cli demo

PYTHONPATH=src python paper/paper_analysis.py      > paper/paper_analysis.json   # held-out ECE, abstention, tiers, provenance shares, audit tamper test
PYTHONPATH=src python paper/baseline_iforest_raw.py > paper/baseline_sweep.json   # raw-measurement Isolation Forest, threshold sweep (Fig. 3)
PYTHONPATH=src python paper/ablation_norelay.py                                    # no relay CT -> reports/abl_norelay/metrics.md (Table VII)
python paper/figure_data_tex.py . > paper/ctdrift_15min.dat                        # data table drawn in Fig. 4
```

| Output in this folder | Used for |
|---|---|
| `paper_analysis.json` | Table VI, Section IV-E (calibration, abstention, tiers, trusted stream, audit) |
| `baseline_sweep.json` | Fig. 3 (raw-data Isolation Forest operating points) |
| `ablation_norelay_metrics.md` | Table VII (copy of `reports/abl_norelay/metrics.md`) |

`ablation_norelay.py` writes a 26 MB dataset to `data/generated/abl_norelay/`; do not commit it.
Latency values vary by machine; all other numbers are deterministic from seed 20261015.
