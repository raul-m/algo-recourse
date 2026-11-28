#!/usr/bin/env python3
"""Summary numbers for the CounterNet models trained with the CounterNet paper's Table 7
settings, derived from the grids, the selected configurations and the published methods' results.

  * ``phases``: across both regularizers and all three datasets, how many jointly trained and
    two-phase configurations are on par with the feasibility baseline in validity and accuracy
    (at most 0.005 lower) or higher, the selection rule's candidates;
  * ``joint_schedules``: the same count per joint schedule, summed over both regularizers;
  * ``selected``: phase, schedule, k and weight of each regularizer's selected configuration;
  * ``best_by_k``: for each regularizer, dataset and joint schedule, the largest recourse-cost
    reduction (%) among the candidates at each k;
  * ``vs_published``: the recourse cost of the method the rule picks on each dataset (the lower of
    the two selected configurations) against CT (arm C, the feasibility set) and Model-approx
    (C1 with the feasibility set, alpha = 1, seed 42), as the relative difference in percent;
  * ``speedup``: how many times faster both selected configurations generate the counterfactuals
    for the whole test set than Model-approx and CT, per dataset and as a range;
  * ``adult_age``: on Adult, the mean increase in age, in years, of the feasibility baseline's and
    both selected configurations' counterfactuals, over the rejected individuals who receive valid
    recourse (as for recourse cost) and over all test rows;
  * ``immutable_sensitivity``: for each immutable feature, the mean absolute input gradient of the
    predicted probability (results_model_stats.py --t7) of the feasibility baseline and of
    regularizer B's selected configuration, and the relative change in percent.
Read-only. Run from jax-relax/ with
    PYTHONPATH=. .venv/bin/python -I utils/results_conclusions_numbers.py
Writes utils/stats/results_conclusions_numbers.json.
"""
import json
import sys
from pathlib import Path

import jax.numpy as jnp
import jax.random as jrand
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "utils"))
import table7_check as K          # noqa: E402
import results_model_stats as R   # noqa: E402

G = ROOT / "trained_models/table7_grid"
FIG = ROOT / "utils/stats"
OUT = FIG / "results_conclusions_numbers.json"
ON_PAR = 0.005
REGS = (("proximity", "A"), ("gradient", "B"))
DATASETS = ("adult", "credit", "oulad")
MODEL_APPROX = "c1 a1|42"


def grid(ds):
    b = pd.read_csv(G / f"{ds}_baseline.csv").iloc[0]
    g = pd.read_csv(G / f"{ds}_grid_results.csv")
    g["dcost"] = 100 * (g.recourse_cost / b.recourse_cost - 1)
    g["cand"] = (g.validity >= b.validity - ON_PAR - 1e-9) & (g.acc >= b.acc - ON_PAR - 1e-9)
    return b, g


def grid_numbers():
    phases = {ph: [0, 0] for ph in ("joint", "two-phase")}
    sched = {}
    selected, best_by_k = {}, {}
    for ds in DATASETS:
        _, g = grid(ds)
        for loss, reg in REGS:
            s = g[g.loss == loss]
            for ph in phases:
                q = s[s.phase == ph]
                phases[ph][0] += int(q.cand.sum())
                phases[ph][1] += int(len(q))
            j = s[s.phase == "joint"]
            for sc, q in j.groupby("schedule"):
                c = sched.setdefault(sc, [0, 0])
                c[0] += int(q.cand.sum())
                c[1] += int(len(q))
                best_by_k.setdefault(reg, {}).setdefault(ds, {})[sc] = {
                    str(int(k)): (round(float(-r.dcost.min()), 3) if len(r := qk[qk.cand]) else None)
                    for k, qk in q.groupby("k")}
            sel = s[s.cand].sort_values("recourse_cost").iloc[0]
            selected.setdefault(reg, {})[ds] = {
                "model": sel.model, "phase": sel.phase, "schedule": sel.schedule,
                "k": int(sel.k), "lambda_4": float(sel.lambda_4), "recourse_cost": float(sel.recourse_cost),
                "dcost": float(sel.dcost)}
    return ({ph: {"on_par_or_higher": v[0], "of": v[1]} for ph, v in phases.items()},
            {sc: {"on_par_or_higher": v[0], "of": v[1]} for sc, v in sched.items()},
            selected, best_by_k)


def vs_published(selected):
    ct = json.loads((FIG / "results_page_ct_stats.json").read_text())
    ma = json.loads((FIG / "model_approx_seed42_metrics.json").read_text())
    out = {}
    for ds in DATASETS:
        reg = min(("A", "B"), key=lambda r: selected[r][ds]["recourse_cost"])
        c = selected[reg][ds]["recourse_cost"]
        c_ct = ct[ds]["C"]["recourse_cost"]
        c_ma = ma[f"{ds}|{MODEL_APPROX}"]["recourse_cost"]
        out[ds] = {"method": f"regularizer {reg}", "recourse_cost": c,
                   "ct": {"recourse_cost": c_ct, "recourse_validity": ct[ds]["C"]["recourse_validity"],
                          "lower_by_pct": 100 * (1 - c / c_ct)},
                   "model_approx": {"recourse_cost": c_ma,
                                    "recourse_validity": ma[f"{ds}|{MODEL_APPROX}"]["recourse_validity"],
                                    "lower_by_pct": 100 * (1 - c / c_ma)}}
    return out


def speedup(selected):
    """How many times faster both selected configurations generate the counterfactuals for the whole
    test set than Model-approx (model_approx_timing.py, one pass, C1 alpha = 1, seed 42) and CT (arm C,
    median over its evaluation settings); CounterNet times as recorded in results_page_t7_stats.json."""
    t7 = json.loads((FIG / "results_page_t7_stats.json").read_text())
    ct = json.loads((FIG / "results_page_ct_stats.json").read_text())
    ma = json.loads((FIG / "model_approx_timing.json").read_text())
    out, vs_ma, vs_ct = {}, [], []
    for ds in DATASETS:
        t_ma, t_ct = ma[f"{ds}|{MODEL_APPROX}"]["time_ms"], ct[ds]["C"]["time_ms"]
        out[ds] = {"model_approx_ms": t_ma, "ct_ms": t_ct}
        for reg in ("A", "B"):
            t = t7[ds][f"{reg}_best"]["time_ms"]
            out[ds][reg] = {"time_ms": t, "x_model_approx": t_ma / t, "x_ct": t_ct / t}
            vs_ma.append(t_ma / t); vs_ct.append(t_ct / t)
    out["range"] = {"x_model_approx": [min(vs_ma), max(vs_ma)], "x_ct": [min(vs_ct), max(vs_ct)]}
    return out


def adult_age():
    ds = "adult"
    sp, paths, fav = R.SPEC[ds], R.t7_paths(ds), K.FAV[ds]
    out = {}
    for key in ("baseline", "reg_a", "reg_b"):
        net, dm = R.load_net(sp, None, True, K.TABLE7[ds], paths[key])
        idx = {f.name: rng for f, rng in zip(dm.features, dm.features.feature_indices)}
        s, e = idx["age"]
        sc = [f for f in dm.features if f.name == "age"][0].transformation.transformer
        years = float(np.ravel(sc.max_)[0] - np.ravel(sc.min_)[0])
        X = np.asarray(dm["test"][0]); Xj = jnp.asarray(X)
        CF = np.asarray(net.module.generate_cf(net.params, jrand.PRNGKey(0), Xj))
        yx = np.asarray(net.pred_fn(Xj)).argmax(-1)
        yc = np.asarray(net.pred_fn(jnp.asarray(CF))).argmax(-1)
        ok = (yx != fav) & (yc != yx)
        d = (CF[:, s:e] - X[:, s:e]).sum(1) * years
        out[key] = {"model": paths[key].parent.name, "age_range_years": years,
                    "valid_recourse": int(ok.sum()),
                    "mean_age_increase_recourse": float(d[ok].mean()),
                    "median_age_increase_recourse": float(np.median(d[ok])),
                    "mean_age_increase_all_rows": float(d.mean())}
    return out


def immutable_sensitivity():
    d = json.loads((FIG / "results_model_stats_t7.json").read_text())
    out = {}
    for ds in DATASETS:
        s = d[ds]["sensitivity"]
        out[ds] = {f: {"baseline": s["baseline"][f], "reg_b": s["reg_b"][f],
                       "change_pct": 100 * (s["reg_b"][f] / s["baseline"][f] - 1)}
                   for f in d[ds]["immutable"]}
    return out


def main():
    phases, sched, selected, best_by_k = grid_numbers()
    out = {"phases": phases, "joint_schedules": sched, "selected": selected,
           "best_by_k": best_by_k, "vs_published": vs_published(selected), "speedup": speedup(selected),
           "adult_age": adult_age(),
           "immutable_sensitivity": immutable_sensitivity()}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
