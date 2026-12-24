"""The failure gallery: every way the engine and the networks go wrong, measured.

F1 float32 drift is produced by E1 (parity.py) and F6 (every failing E2 cell) by E2.
This script produces:
  F2 softmax overflow without max subtraction
  F3 dead ReLUs at high learning rate
  F4 SGD divergence past the stable learning rate 2 / lambda_max (the quadratic bound)
  F5 finite-difference failures at ReLU kinks and max-pool ties
"""
from __future__ import annotations

from experiments import common  # noqa: I001

import time

import numpy as np

import evalkit
from experiments.data import load
from nano import Tensor, cross_entropy_composed, maxpool2d, nn, optim, probes, softmax_cross_entropy
from nano.gradcheck import H_DEFAULT, gradcheck


# ------------------------------------------------------------------------- F2 softmax overflow
def softmax_overflow() -> dict:
    """Scale the logits up and record what breaks first in softmax -> log -> NLL without a max shift.

    Three things fail, in this order: the squared denominator in the VJP of p = e / sum(e) overflows (NaN
    gradient); the true class's probability underflows to 0 (loss = -log 0); e^z itself overflows.
    """
    rng = np.random.default_rng(0)
    z0, y = rng.standard_normal((8, 10)), rng.integers(0, 10, 8)
    scales = np.logspace(0, 4, 401)
    size = scales * np.abs(z0).max()
    first = lambda ok: float(size[np.argmin(ok)]) if not np.all(ok) else None
    out = {}
    for dname, dt in (("float64", np.float64), ("float32", np.float32)):
        rows = []
        with np.errstate(all="ignore"):
            for s in scales:
                z = (s * z0).astype(dt)
                a, b = Tensor(z, requires_grad=True), Tensor(z, requires_grad=True)
                lf, lc = softmax_cross_entropy(a, y=y), cross_entropy_composed(b, y)
                lf.backward()
                lc.backward()
                rows.append((lf.item(), np.isfinite(a.grad).all(), lc.item(), np.isfinite(b.grad).all(),
                             np.isfinite(np.exp(z)).all()))
        fused, fused_ok, composed, grad_ok, exp_ok = map(np.array, zip(*rows))
        out[dname] = {"max_logit": size.tolist(), "fused": fused, "composed": composed,
                      "gradient_breaks_at": first(grad_ok), "loss_breaks_at": first(np.isfinite(composed)),
                      "exp_overflows_at": first(exp_ok), "fused_all_finite": bool(fused_ok.all() and np.isfinite(fused).all())}
    plt = common.plt()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, dname in zip(axes, ("float32", "float64")):
        d, col = out[dname], common.PALETTE[dname]
        ax.loglog(size, d["fused"], color=col, lw=5, alpha=0.3, label="fused, max-shifted")
        ax.loglog(size, np.where(np.isfinite(d["composed"]), d["composed"], np.nan), color=col, lw=1.8,
                  label="softmax -> log -> NLL")
        for k, (key, lab) in enumerate((("gradient_breaks_at", "gradient is NaN"), ("loss_breaks_at", "loss is inf"),
                                        ("exp_overflows_at", "e^z overflows"))):
            ax.axvline(d[key], color="k", ls=(":", "--", "-")[k], lw=1, label=f"{lab} from |z| = {d[key]:.0f}")
        ax.set_xlabel("largest |logit| in the batch")
        ax.set_title(dname)
        ax.legend(fontsize=8, loc="upper left")
    axes[0].set_ylabel("cross-entropy loss")
    fig.suptitle("F2: without the max shift, the gradient dies well before e^z overflows", y=1.02)
    return {**out, "figure": common.save(fig, "f2_softmax_overflow.png")}


# --------------------------------------------------------------------------- F3 dead ReLUs
def dead_relus(seeds=tuple(common.SEEDS["seeds"][:3])) -> dict:
    X, y = load("mnist", "train", n=5000)
    lrs = [0.01, 0.1, 0.3, 0.4, 0.5]
    steps = 100 if common.QUICK else 400
    res = {}
    for lr in lrs:
        traces, finals, losses, diverged = [], [], [], []
        for seed in seeds:
            model = nn.mlp(784, 128, 4, 10, act="relu", init="he", rng=np.random.default_rng(seed))
            probe = probes.ActivationProbe(model)
            opt = optim.SGD(model.parameters(), lr=lr)
            order = common.batch_schedule(len(y), 128, steps, seed)
            trace, loss_v = [], np.nan
            with np.errstate(all="ignore"):
                for t, idx in enumerate(order):
                    if t % 20 == 0:
                        model(Tensor(X[:512]))
                        trace.append(probe.summary()["max_dead"])
                    loss = softmax_cross_entropy(model(Tensor(X[idx])), y=y[idx])
                    loss_v = loss.item()
                    if not np.isfinite(loss_v):  # the trace stops: divergence, not death, ends this run
                        diverged.append(t)
                        break
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                else:
                    model(Tensor(X[:512]))
                    trace.append(probe.summary()["max_dead"])
                    finals.append(trace[-1])
            traces.append(trace)
            losses.append(loss_v)
        n = max(len(t) for t in traces)
        res[f"{lr:g}"] = {"dead_final": evalkit.bootstrap_ci(finals, n_boot=2000) if finals else evalkit.metric(None),
                          "diverged_seeds": len(diverged), "diverged_at_step": diverged, "final_batch_loss": losses,
                          "traces": traces,
                          "trace_mean": np.nanmean([t + [np.nan] * (n - len(t)) for t in traces], axis=0).tolist()}
    plt = common.plt()
    fig, ax = plt.subplots(figsize=(7, 4))
    cmap = plt.get_cmap("magma")
    for k, lr in enumerate(lrs):
        r = res[f"{lr:g}"]
        col = cmap(0.1 + 0.75 * k / len(lrs))
        lab = f"lr = {lr:g}" + (f" ({r['diverged_seeds']}/3 seeds: loss NaN by step {max(r['diverged_at_step'])})"
                                if r["diverged_seeds"] else "")
        for j, tr in enumerate(r["traces"]):
            ax.plot(np.arange(len(tr)) * 20, tr, color=col, lw=1.6, alpha=0.9, label=lab if j == 0 else None)
            if len(tr) < n:  # this seed's loss became non-finite: mark where the trace stops
                ax.plot((len(tr) - 1) * 20, tr[-1], "x", color=col, ms=9, mew=2.2)
    ax.set_xlabel("SGD step")
    ax.set_ylabel("fraction of dead units (worst layer)")
    ax.set_title("F3: high learning rates kill ReLUs for good (He init, 4 x 128, 3 seeds)")
    ax.legend()
    return {"lrs": lrs, "steps": steps, "results": res, "figure": common.save(fig, "f3_dead_relus.png")}


# -------------------------------------------------------------------- F4 SGD divergence bound
def sgd_divergence() -> dict:
    """Least squares L(w) = ||Xw - y||^2 / 2N has Hessian H = X^T X / N; GD diverges iff lr > 2 / lambda_max."""
    rng = np.random.default_rng(0)
    n, d = 200, 20
    X = rng.standard_normal((n, d)) * np.linspace(0.2, 3.0, d)  # anisotropic: lambda_max >> lambda_min
    y = X @ rng.standard_normal(d) + 0.1 * rng.standard_normal(n)
    lam = np.linalg.eigvalsh(X.T @ X / n)
    lr_star = 2 / lam.max()

    def run(lr, steps=300):
        w = Tensor(np.zeros(d), requires_grad=True)
        hist = []
        with np.errstate(all="ignore"):
            for _ in range(steps):
                r = Tensor(X) @ w.reshape(d, 1) - Tensor(y.reshape(n, 1))
                loss = (r * r).mean() * 0.5
                hist.append(loss.item())
                w.grad = None
                loss.backward()
                w.data = w.data - lr * w.grad
        return hist

    factors = [0.5, 0.9, 0.99, 1.01, 1.1]
    curves = {f"{c:g}": run(c * lr_star) for c in factors}
    lo, hi = 0.5 * lr_star, 1.5 * lr_star  # bisection for the empirical stability edge
    for _ in range(40):
        mid = (lo + hi) / 2
        h = run(mid, 2000)
        lo, hi = (mid, hi) if np.isfinite(h[-1]) and h[-1] <= h[0] * 10 else (lo, mid)
    plt = common.plt()
    fig, ax = plt.subplots(figsize=(7, 4))
    cmap = plt.get_cmap("coolwarm")
    for k, c in enumerate(factors):
        ax.semilogy(np.minimum(curves[f"{c:g}"], 1e30), color=cmap(k / (len(factors) - 1)), lw=1.6,
                    label=f"lr = {c:g} x 2/lambda_max")
    ax.set_xlabel("gradient-descent step")
    ax.set_ylabel("loss")
    ax.set_title("F4: the quadratic bound lr < 2 / lambda_max is exactly the edge")
    ax.legend(fontsize=8)
    return {"lambda_max": float(lam.max()), "lambda_min": float(lam.min()), "lr_bound": float(lr_star),
            "lr_empirical_edge": float(lo), "relative_gap": float(abs(lo - lr_star) / lr_star),
            "final_loss": {k: v[-1] for k, v in curves.items()}, "figure": common.save(fig, "f4_sgd_divergence.png")}


# ---------------------------------------------------------------- F5 FD at kinks and ties
def fd_blind_spots() -> dict:
    dists = np.logspace(-10, -3, 29)
    relu_err, pool_err = [], []
    for dist in dists:
        x = Tensor(np.array([dist, -dist, 1.0]), requires_grad=True)
        relu_err.append(gradcheck(lambda t: t.relu(), x)[0])
        w = Tensor(np.array([[[[1.0, 1.0 + dist], [0.3, -0.2]]]]), requires_grad=True)  # near-tie in one window
        pool_err.append(gradcheck(lambda t: maxpool2d(t, k=2), w)[0])
    plt = common.plt()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.loglog(dists, np.maximum(relu_err, 1e-17), marker=".", label="ReLU at distance d from the kink")
    ax.loglog(dists, np.maximum(pool_err, 1e-17), marker=".", label="max-pool with two values d apart")
    ax.axvline(H_DEFAULT, color="k", ls="--", lw=0.8)
    ax.text(H_DEFAULT * 1.3, 1e-12, f"h = {H_DEFAULT:.0e}", fontsize=8)
    ax.set_xlabel("distance d to the kink / tie")
    ax.set_ylabel("gradcheck relative error")
    ax.set_title("F5: finite differences fail within h of a kink or tie")
    ax.legend(fontsize=8)
    return {"distance": dists.tolist(), "relu_err": relu_err, "maxpool_err": pool_err,
            "figure": common.save(fig, "f5_fd_kinks.png")}


def main():
    t0 = time.perf_counter()
    f2 = softmax_overflow()
    print("F2", {k: (v["gradient_breaks_at"], v["loss_breaks_at"], v["exp_overflows_at"]) for k, v in f2.items() if k != "figure"})
    f4 = sgd_divergence()
    print("F4 bound", f4["lr_bound"], "empirical", f4["lr_empirical_edge"], "gap", f4["relative_gap"])
    f5 = fd_blind_spots()
    f3 = dead_relus()
    print("F3", {k: v["dead_final"]["value"] for k, v in f3["results"].items()})
    metrics = {
        **{f"f2_{what}_{d}": evalkit.metric(f2[d][what], unit="max |logit|") for d in ("float32", "float64")
           for what in ("gradient_breaks_at", "loss_breaks_at", "exp_overflows_at")},
        "f4_bound_relative_gap": evalkit.metric(f4["relative_gap"], method="bisection, 40 halvings, 2000 steps"),
    }
    for lr, r in f3["results"].items():
        metrics[f"f3_dead_fraction_lr{lr}"] = evalkit.metric(r["dead_final"])
    evalkit.write_fragment("FAILURES", {
        "title": "Failure gallery: overflow, dead ReLUs, the SGD stability bound, FD blind spots",
        "metrics": metrics,
        "tables": {"F2": {k: v for k, v in f2.items() if k != "figure"}, "F3": f3, "F4": f4, "F5": f5},
        "figures": [f2["figure"], f3["figure"], f4["figure"], f5["figure"]],
        "runtime_s": time.perf_counter() - t0,
        "notes": ["F1 (float32 drift) is figure e1_float32_drift.png; F6 (failing E2 cells) is in E2."],
    }, common.OUT)


if __name__ == "__main__":
    main()
