#!/usr/bin/env python3
"""CT with the counterfactual search kept to the observed range, a check on CT's range rule.

CT's released code bounds each feature during its counterfactual search to
[min(x_min, mu - 2 sd), max(x_max, mu + 2 sd)] of the training data, which admits values below the
observed minimum. The main CT results keep this bound, as released. As a check, CT's trained models
(arm C, the feasibility set) were evaluated again with CT's original evaluation and the same ten
search settings, but with each feature bounded by its observed training minimum and maximum
(ct_harness/counternet_style_eval.jl with OBSERVED_DOMAIN=1, outputs in eval_snapped_inrange*;
the models are not retrained). This script compares the two evaluations with the measures of
results_page_ct_stats.py, averaged over the ten settings, and the recourse cost of the method the
selection rule picks on each dataset against CT under both (from results_conclusions_numbers.json).

Read-only with respect to all runs. Run from jax-relax/ with
    PYTHONPATH=. .venv/bin/python utils/results_ct_inrange.py
Writes utils/stats/results_ct_inrange.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import results_page_ct_stats as S

R = S.R
FIG = R.ROOT / "utils/stats"
OUT = FIG / "results_ct_inrange.json"
KEYS = ("acc", "validity", "recourse_validity", "proximity", "recourse_cost", "viol_any")


def below_min(d, blk):
    """Share of counterfactuals with a value below the observed minimum (0 after min-max scaling)."""
    CF = R.snap(np.loadtxt(d / "experiment_1_counterfactuals.csv", delimiter=","), blk)
    return float((CF < -1e-6).any(1).mean())


def main():
    selected = json.loads((FIG / "results_conclusions_numbers.json").read_text())["vs_published"]
    out = {}
    for ds, (dn, arms) in S.ARMS.items():
        dm = R.SPEC[ds]["load"](R.SPEC[ds]["fixed"])
        blk = R.blocks(dm)
        X = np.loadtxt(S.CT_DATA / ds / "X_test.csv", delimiter=",")
        base = S.CT_RUNS / arms["C"] / "mlp" / dn
        res = {}
        for name, subs in (("reported", S.SETTINGS),
                           ("in_range", [s.replace("eval_snapped", "eval_snapped_inrange")
                                         for s in S.SETTINGS])):
            missing = [s for s in subs if not (base / s / "summary.json").exists()]
            assert not missing, (ds, missing)
            per = [S.setting(ds, X, blk, dm, base / s) for s in subs]
            res[name] = {k: float(np.mean([p[k] for p in per])) for k in KEYS}
            res[name]["below_observed_min"] = float(np.mean([below_min(base / s, blk) for s in subs]))
        r, q = res["reported"], res["in_range"]
        res["change_pct"] = {k: 100 * (q[k] / r[k] - 1) for k in ("proximity", "recourse_cost")}
        sel = selected[ds]
        res["selected"] = {"method": sel["method"], "recourse_cost": sel["recourse_cost"],
                           "lower_than_ct_pct_reported": 100 * (1 - sel["recourse_cost"] / r["recourse_cost"]),
                           "lower_than_ct_pct_in_range": 100 * (1 - sel["recourse_cost"] / q["recourse_cost"])}
        out[ds] = res
        print(ds, {k: (round(r[k], 4), round(q[k], 4)) for k in KEYS},
              {k: round(v, 2) for k, v in res["change_pct"].items()},
              sel["method"], round(res["selected"]["lower_than_ct_pct_reported"], 1), "->",
              round(res["selected"]["lower_than_ct_pct_in_range"], 1), flush=True)
    OUT.write_text(json.dumps(out, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
