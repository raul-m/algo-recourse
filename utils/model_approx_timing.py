"""Model-approx's counterfactual generation time, measured like CounterNet's (results_page_t7_stats.py):
the counterfactuals for the whole test set are generated in one pass, here with 10 draws per person
(the frozen classifier's prediction for the target class, encoding, sampling, decoding and the hard
categorical decoding), and the time is the median of 30 runs after one warm-up run. Every
Model-approx variant is timed (C1 and C2, native and with the feasibility set at
alpha = 1, generator seed 42). Model-approx's own evaluation code generates in batches of 512 rows,
which takes longer; the batched times are recorded as well, for comparison only.

Read-only with respect to all trained models. Needs torch (the Model-approx environment):

    .venv-cf-feasibility/bin/python utils/model_approx_timing.py      (from the jax-relax root)

Writes utils/stats/model_approx_timing.json.
"""
import json, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_approx_seed42_metrics as M

base, c2, md = M.base, M.c2, M.md
OUT = M.ROOT / "utils/stats/model_approx_timing.json"
RUNS, SEED, BATCH_EVAL = 30, 42, 512


def decoder_policy(ds, row):
    if ds == "adult":
        old = base.DEFAULT_OUT if row.startswith("c1") else c2.OUT
        return base.AdultPolicy(base.load_data(old)[1])
    return md.Policy(md.load_data(md.OUT / ds)[1])


def median_ms(model, clf, x, policy, cfg, batch):
    def one(xb):
        target = 1 - clf(xb).argmax(-1)
        mean, var = model.encode(xb, target)
        z = mean[None] + var.sqrt()[None] * torch.randn(cfg.eval_samples, len(xb), cfg.latent_dim)
        label = target.to(xb.dtype)[None, :, None].expand(cfg.eval_samples, -1, -1)
        raw = model.decoder_mean(torch.cat([z, label], -1).reshape(-1, cfg.latent_dim + 1))
        return policy.decode(raw.reshape(cfg.eval_samples, len(xb), -1))

    def run():
        with torch.no_grad():
            return [one(x[o:o + batch]) for o in range(0, len(x), batch)]

    run()                                  # warm-up
    ts = []
    for _ in range(RUNS):
        t = time.perf_counter(); run(); ts.append(time.perf_counter() - t)
    return float(np.median(ts) * 1e3)


def main():
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    out = {}
    for (ds, row, seed), (x, _, clf, _, path, _) in M.runs().items():
        if seed != SEED:
            continue
        cfg = c2.C2Config() if (ds == "adult" and row.startswith("c2")) else base.Config()
        saved = torch.load(Path(path).parent / "generator.pt", map_location="cpu", weights_only=True)
        model = base.ModelApproxCF(x.shape[1], cfg.latent_dim).eval()
        model.load_state_dict(saved["state_dict"])
        xt = torch.from_numpy(x)
        policy = decoder_policy(ds, row)
        one_pass = median_ms(model, clf, xt, policy, cfg, len(x))
        batched = median_ms(model, clf, xt, policy, cfg, BATCH_EVAL)
        out[f"{ds}|{row}|{seed}"] = {"time_ms": one_pass, "time_ms_batches_of_512": batched,
                                     "n_test": int(len(x)), "draws": int(cfg.eval_samples), "runs": RUNS}
        print(ds, row, seed, f"one pass {one_pass:.1f} ms, batches of 512 {batched:.1f} ms", flush=True)
    OUT.write_text(json.dumps(out, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
