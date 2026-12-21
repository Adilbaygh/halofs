"""Run time of the exact minimax regret solver against m, the number of groups (Section 3.3: O(N_k^2 p k))."""
import json
import time

import numpy as np
from _common import ROOT

from halofs.optimization import solve_minimax_regret
from halofs.optimization.coverage import default_weights

rng = np.random.default_rng(0)
p, rows = 20, []
for m in [4, 6, 8, 10, 12]:
    for k in [2, 3]:
        L = rng.uniform(0, 0.5, (p, m))
        U = np.minimum(1, L + rng.uniform(0, 0.3, (p, m)))
        t = time.perf_counter()
        r = solve_minimax_regret(L, U, default_weights(p), k)
        rows.append({"m": m, "k": k, "N_k": len(r.sets), "seconds": round(time.perf_counter() - t, 3)})
        print(rows[-1])
(ROOT / "results/tables").mkdir(parents=True, exist_ok=True)
(ROOT / "results/tables/runtime.json").write_text(json.dumps(rows, indent=2))
