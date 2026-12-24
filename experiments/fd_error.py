"""E6: finite-difference error vs step size h, float64 and float32 (the U-curve).

Central differences have truncation error ~ h^2 |f'''| / 6 and rounding error ~ eps |f| / h,
so the total error is minimised near h* ~ (3 eps)^(1/3): 8.7e-6 in float64 and 7.1e-3 in
float32. This experiment measures the curve for every op case; the gradcheck step H_DEFAULT is
chosen from it.
"""
from __future__ import annotations

from experiments import common  # noqa: I001

import time

import numpy as np

import evalkit
from experiments.op_cases import cases, run_nano
from nano import Tensor
from nano.gradcheck import H_DEFAULT, numerical_grad, rel_error

GRID = {"float64": np.logspace(-1, -13, 25), "float32": np.logspace(-0.5, -7, 14)}
# Ops whose output is nonlinear and smooth in the first input. The others are linear or piecewise linear in
# it, so they have no truncation error, no U-shape, and no meaningful best h.
CURVED = ["exp", "log", "tanh", "sigmoid", "pow", "pow_int", "logsumexp", "softmax_cross_entropy"]
EPS = {"float64": np.finfo(np.float64).eps, "float32": np.finfo(np.float32).eps}


def curve(case, dtype_name: str, grid, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    xs = case.inputs(rng)
    out, _ = run_nano(case, xs)
    u = rng.standard_normal(out.shape)
    _, grads = run_nano(case, xs, u)  # float64 analytic gradient = reference
    dt = np.float64 if dtype_name == "float64" else np.float32
    errs = []
    for h in grid:
        x32 = [x.astype(dt) for x in xs]
        f = lambda: float(np.sum(u.astype(dt) * case.nano_fn(*[Tensor(x) for x in x32]).data))  # noqa: E731
        num = numerical_grad(f, x32[0], h=dt(h))
        errs.append(rel_error(grads[0], num))
    return errs


def main():
    t0 = time.perf_counter()
    table, at_default = {}, {}
    for c in cases():
        table[c.name] = {}
        for dname, grid in GRID.items():
            errs = curve(c, dname, grid)
            best = int(np.argmin(errs))
            table[c.name][dname] = {"h": grid.tolist(), "rel_err": errs, "best_h": float(grid[best]), "best_err": errs[best]}
        at_default[c.name] = curve(c, "float64", [H_DEFAULT])[0]
        print(f"  {c.name:22s} best h {table[c.name]['float64']['best_h']:.1e}  at default {at_default[c.name]:.1e}", flush=True)
    best64, best32 = (np.array([table[o][d]["best_h"] for o in CURVED]) for d in ("float64", "float32"))
    fig = figure(table)
    evalkit.write_fragment("E6", {
        "title": "E6 finite-difference error vs step size h",
        "config": {"ops": list(table), "curved_ops": CURVED, "gradcheck_h": H_DEFAULT, "grid": {k: v.tolist() for k, v in GRID.items()}, "reference": "float64 analytic VJP"},
        "metrics": {
            "best_h_float64_geomean": evalkit.metric(float(10 ** np.mean(np.log10(best64))), n=len(best64),
                                                     method="geometric mean over the curved ops"),
            "best_h_float32_geomean": evalkit.metric(float(10 ** np.mean(np.log10(best32))), n=len(best32),
                                                     method="geometric mean over the curved ops"),
            "theory_h_float64": evalkit.metric(float((3 * EPS["float64"]) ** (1 / 3)), method="(3 eps)^(1/3)"),
            "theory_h_float32": evalkit.metric(float((3 * EPS["float32"]) ** (1 / 3)), method="(3 eps)^(1/3)"),
            "max_err_at_default_h": evalkit.metric(max(at_default.values()), n=len(at_default), method=f"h = {H_DEFAULT:g}"),
        },
        "tables": {"curves": table, "error_at_gradcheck_h": at_default}, "figures": [fig, grid_figure(table)], "runtime_s": time.perf_counter() - t0,
    }, common.OUT)


def figure(table) -> str:
    plt = common.plt()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    cmap = plt.get_cmap("tab10")
    for ax, dname in zip(axes, GRID):
        for k, (name, d) in enumerate((o, table[o]) for o in [*CURVED, 'matmul', 'conv2d']):
            ax.loglog(d[dname]["h"], np.maximum(d[dname]["rel_err"], 1e-17), marker=".", lw=1.2, color=cmap(k),
                      label=name)
            ax.scatter([d[dname]["best_h"]], [max(d[dname]["best_err"], 1e-17)], color=cmap(k), s=50,
                       edgecolor="k", zorder=5)
        hstar = (3 * EPS[dname]) ** (1 / 3)
        ax.axvline(hstar, color="k", ls="--", lw=0.9)
        ax.text(hstar * 1.3, 3e-1, "h* = (3 eps)^(1/3)", fontsize=8)
        if dname == "float64":
            ax.axvline(H_DEFAULT, color=common.PALETTE["float64"], ls=":", lw=1.2)
            ax.text(H_DEFAULT / 1.5, 3e-15, f"gradcheck h = {H_DEFAULT:.0e}", fontsize=8, color=common.PALETTE["float64"])
            ax.axhline(1e-7, color="k", ls=":", lw=0.8)
            ax.text(1e-12, 1.5e-7, "A1 bound", fontsize=8)
        ax.invert_xaxis()
        ax.set_xlabel("step size h (decreasing ->)")
        ax.set_title(f"{dname}: truncation (left) vs rounding (right)")
    axes[0].set_ylabel("relative error vs analytic gradient")
    axes[1].legend(fontsize=8, ncol=2)
    fig.suptitle("E6: the finite-difference U-curve; dots mark the best h per op", y=1.02)
    return common.save(fig, "e6_fd_error.png")


def grid_figure(table) -> str:
    """One small panel per op case, float64 and float32."""
    plt = common.plt()
    cols = 7
    rows = -(-len(table) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(14, 1.9 * rows), sharex=True, sharey=True)
    for ax in axes.flat[len(table):]:
        ax.axis("off")
    for ax, (name, d) in zip(axes.flat, table.items()):
        for dname in GRID:
            ax.loglog(d[dname]["h"], np.maximum(d[dname]["rel_err"], 1e-17), color=common.PALETTE[dname], lw=1.3)
            ax.plot(d[dname]["best_h"], max(d[dname]["best_err"], 1e-17), "o", ms=4, color=common.PALETTE[dname])
        ax.axvline(H_DEFAULT, color="k", lw=0.7, ls=":")
        ax.set_title(name, fontsize=8)
    axes.flat[0].invert_xaxis()
    fig.supxlabel("step size h (decreasing ->)")
    fig.supylabel("relative error")
    fig.suptitle(f"E6 for every op case: float64 (blue), float32 (orange), best h (dot), gradcheck h = {H_DEFAULT:.0e} (dotted)")
    fig.tight_layout()
    return common.save(fig, "e6_fd_error_all_ops.png")


if __name__ == "__main__":
    main()
