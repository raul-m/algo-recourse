#!/usr/bin/env python3
"""Counts over the regularizer grids trained with the CounterNet paper's Table 7 settings.

For each dataset and regularizer (A: loss "proximity", B: loss "gradient"), from
trained_models/table7_grid/{ds}_grid_results.csv and {ds}_baseline.csv:
  * ``on_par_or_higher``: configurations whose validity and accuracy are each on par with the
    feasibility baseline's (at most 0.005 apart) or higher, the selection rule's candidates;
  * ``above``: of these, how many have a validity, an accuracy, or both above the baseline's;
  * ``lower_cost``: of these, how many have a lower recourse cost, with the sorted relative
    changes of recourse cost (``dcost``, %), their median and how many lie within 2%;
  * ``by_phase``: the same counts and the range of dcost for joint and two-phase training, the
    joint ones per schedule, and the two-phase candidates per weight;
  * ``selected`` and ``lowest_proximity``: the configuration the rule picks (lowest recourse
    cost) and the candidate with the lowest proximity;
  * ``median_validity``: the median validity of all 90 configurations at each weight.
Read-only. Run from jax-relax/ with
    .venv/bin/python -I utils/results_grid_counts.py
Writes utils/stats/results_grid_counts.json.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
G = ROOT / "trained_models/table7_grid"
OUT = ROOT / "utils/stats/results_grid_counts.json"
ON_PAR = 0.005


def main():
    out, totals = {}, {"A": [0, 0], "B": [0, 0]}
    for ds in ("adult", "credit", "oulad"):
        b = pd.read_csv(G / f"{ds}_baseline.csv").iloc[0]
        g = pd.read_csv(G / f"{ds}_grid_results.csv")
        g["dcost"] = 100 * (g.recourse_cost / b.recourse_cost - 1)
        g["cand"] = (g.validity >= b.validity - ON_PAR - 1e-9) & (g.acc >= b.acc - ON_PAR - 1e-9)
        out[ds] = {"baseline": {k: float(b[k]) for k in ("validity", "acc", "recourse_validity",
                                                         "recourse_cost", "proximity")}}
        for loss, reg in (("proximity", "A"), ("gradient", "B")):
            s = g[g.loss == loss]
            h = s[s.cand]
            d = h.dcost
            sel = h.sort_values("recourse_cost").iloc[0]
            lp = h.sort_values("proximity").iloc[0]
            phases = {}
            for ph in ("joint", "two-phase"):
                q = h[h.phase == ph]
                phases[ph] = {"of": int((s.phase == ph).sum()), "on_par_or_higher": int(len(q)),
                              "lower_cost": int((q.dcost < 0).sum()),
                              "dcost_min": float(q.dcost.min()) if len(q) else None,
                              "dcost_max": float(q.dcost.max()) if len(q) else None,
                              "abs_dcost_median": float(q.dcost.abs().median()) if len(q) else None}
            j, hj = s[s.phase == "joint"], h[h.phase == "joint"]
            phases["joint_schedules"] = {sc: [int((hj.schedule == sc).sum()), int((j.schedule == sc).sum())]
                                         for sc in sorted(j.schedule.unique())}
            t2 = s[s.phase == "two-phase"]
            phases["two_phase_by_lambda"] = {f"{lam:g}": int(t2[t2.lambda_4 == lam].cand.sum())
                                             for lam in sorted(t2.lambda_4.unique())}
            out[ds][reg] = {
                "on_par_or_higher": int(len(h)),
                "above": {"validity": int((h.validity > b.validity).sum()),
                          "accuracy": int((h.acc > b.acc).sum()),
                          "both": int(((h.validity > b.validity) & (h.acc > b.acc)).sum())},
                "lower_cost": int((d < 0).sum()),
                "dcost_sorted": [round(float(x), 3) for x in sorted(d)],
                "dcost_median": float(d.median()),
                "within_2pct": int((d.abs() <= 2).sum()),
                "by_phase": phases,
                "selected": {"model": sel.model, "phase": sel.phase, "dcost": float(sel.dcost),
                             "proximity": float(sel.proximity), "recourse_cost": float(sel.recourse_cost)},
                "lowest_proximity": {"model": lp.model, "proximity": float(lp.proximity),
                                     "recourse_cost": float(lp.recourse_cost)},
                "median_validity": {f"{lam:g}": float(s[s.lambda_4 == lam].validity.median())
                                    for lam in sorted(s.lambda_4.unique())},
            }
            totals[reg][0] += int(len(h))
            totals[reg][1] += int((d < 0).sum())
            print(ds, reg, len(h), "on par or higher,", int((d < 0).sum()), "lower cost, selected",
                  sel.model, f"{sel.dcost:+.1f}%")
    out["totals"] = {reg: {"on_par_or_higher": v[0], "lower_cost": v[1]} for reg, v in totals.items()}
    OUT.write_text(json.dumps(out, indent=1))
    print("totals", out["totals"], "\nwrote", OUT)


if __name__ == "__main__":
    main()
