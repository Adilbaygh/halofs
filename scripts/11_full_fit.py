"""Full-data selection: groups, representatives, pi, S*, R*, certificate Gamma, 2*eps and the score scale."""
import json

import numpy as np
from _common import ROOT, load_config

from halofs.data.build import build_dataset, to_arrays
from halofs.optimization.coverage import coverage_score
from halofs.pipeline import fit_selector

cfg = load_config("configs/default.yaml")
X, y, blocks = to_arrays(build_dataset(ROOT, cfg), cfg)
tr = cfg["data"]["traits"]
out = {}
for k in [1, 2, 3]:
    fs = fit_selector(X, y, blocks, k, cfg, cfg["seed"])
    r = fs.result
    w = fs.extras["w"]
    mid = (fs.intervals.L + fs.intervals.U) / 2
    out[k] = {"groups": [[tr[int(fs.kept[j])] for j in G] for G in fs.groups],
              "reps": [tr[int(fs.kept[j])] for j in fs.reps], "pi": np.round(fs.pi, 3).tolist(),
              "S_star": [tr[f] for f in fs.features("minimax")],
              "S_maximin": [tr[f] for f in fs.features("maximin")],
              "S_midpoint": [tr[f] for f in fs.features("midpoint")],
              "R_star": round(r.best_regret, 5), "Gamma": None if r.certificate is None else round(r.certificate, 5),
              "two_eps": round(float(fs.extras["regret_bound_2eps"]), 5),
              "F_mid_best": round(float(r.mid_scores.max()), 5),
              "F_L_Sstar": round(coverage_score(fs.intervals.L, r.best_set, w), 5),
              "F_U_Sstar": round(coverage_score(fs.intervals.U, r.best_set, w), 5),
              "n_scenarios": int(fs.intervals.scenarios.shape[0])}
    print(k, out[k])
(ROOT / "results/tables").mkdir(parents=True, exist_ok=True)
(ROOT / "results/tables/full_fit.json").write_text(json.dumps(out, indent=2))
