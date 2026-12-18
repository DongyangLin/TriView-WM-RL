"""Descriptive conditional density fits for Teacher F nonzero side-impact magnitudes."""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from scipy import stats
import torch


def fit(train, test):
    """Fit positive densities in N. Include the Jacobian for log-space fits."""
    out = {}
    for law in (stats.gamma, stats.lognorm, stats.weibull_min):
        params = law.fit(train, floc=0.0)
        out[law.name] = dict(params=params, nll=-law.logpdf(test, *params).mean())
    x = np.log(train)
    for k in (2, 3):
        mu = np.quantile(x, (np.arange(k) + 0.5) / k)
        sd = np.full(k, x.std())
        weights = np.full(k, 1 / k)

        def density(t):
            return stats.norm.logpdf(t[:, None], mu, sd) + np.log(weights)

        for _ in range(150):
            log_p = density(x)
            r = np.exp(log_p - logsumexp(log_p, axis=1, keepdims=True))
            weights = r.mean(axis=0)
            mu = x @ r / r.sum(axis=0)
            sd = np.maximum(0.12, np.sqrt((((x[:, None] - mu) ** 2) * r).sum(axis=0) / r.sum(axis=0)))
        z = np.log(test)
        out[f"lognormal_{k}"] = dict(
            weights=weights.tolist(),
            median_N=np.exp(mu).tolist(),
            log_sd=sd.tolist(),
            nll=(z - logsumexp(density(z), axis=1)).mean(),
        )
    return out


def collect(path):
    d = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["replay"]["data"]
    n = d["wrench"][..., -1, 6:][d["valid"]]
    f = n[..., :2].norm(dim=-1)
    hit = f > (3 * n[..., 2].abs()).clamp_min(1.0)
    opposed = n[..., :2].sum(-2).norm(dim=-1, keepdim=True) < 0.05 * f
    return {
        k: f[v].double().numpy()
        for k, v in [("hit", hit), ("opposed", hit & opposed), ("other", hit & ~opposed)]
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    data = [
        [collect(args.run / f"rank_{i}/model_{s}.pt") for s in (499, 999, 1499, 1999, 2499)] for i in (0, 1)
    ]
    report = {}
    for key in ("hit", "opposed", "other"):
        train, test = [np.concatenate([d[key] for d in a]) for a in data]
        y = np.concatenate((train, test))
        fits = fit(train, test)
        report[key] = dict(
            train=len(train),
            test=len(test),
            mean=y.mean(),
            std=y.std(),
            peak=y.max(),
            p10_25_50_75_90_95_99=np.percentile(y, [10, 25, 50, 75, 90, 95, 99]).tolist(),
            share_over_2kN=(y > 2000.0).mean(),
            tail_force_fraction=y[y > 2000].sum() / y.sum(),
            fits=fits,
        )
        print(
            key,
            len(y),
            np.round(report[key]["p10_25_50_75_90_95_99"], 1),
            [round(v["nll"], 4) for v in fits.values()],
        )
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
