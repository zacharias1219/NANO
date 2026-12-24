"""Data for the Backprop Machine, taken from the running engine so the page invents nothing.

* ``tape``: every op Nano records for a one-hidden-layer E2 network, in execution order, with its
  input/output shapes, its derivation tag, and the arrays its backward closure really keeps alive.
* ``activations``: std of each hidden activation at step 0 for all 54 E2 cells (geometric mean over
  the study seeds, 512 training images, the batch E2's own probe uses).
* ``im2col``: the shapes and per-pixel window counts of a real im2col / col2im call.
"""
from __future__ import annotations

from experiments import common  # noqa: I001

import re

import numpy as np

import evalkit
from experiments.trainability import CONFIG, data
from nano import Tensor, nn, no_grad, probes, softmax_cross_entropy
from nano.conv import col2im, im2col


def saved_arrays(vjp) -> list[dict]:
    """Arrays captured by a VJP closure: what the tape keeps in memory until backward."""
    out = []
    for name, cell in zip(vjp.__code__.co_freevars, vjp.__closure__ or ()):
        if isinstance(cell.cell_contents, np.ndarray):
            out.append({"name": name, "shape": list(cell.cell_contents.shape)})
    return out


def tape(act: str) -> list[dict]:
    (X, y), _ = data(CONFIG)
    b = CONFIG["batch"]
    model = nn.mlp(784, CONFIG["width"], 2, 10, act=act, init="he", rng=np.random.default_rng(0))
    loss = softmax_cross_entropy(model(Tensor(X[:b])), y=y[:b])
    rows = []
    for node in sorted((n for n in loss.topo() if n._ctx is not None), key=lambda n: n.seq):
        op, parents, _, vjp = node._ctx
        rows.append({"op": op.name, "layer": node.scope.split("/")[-1] or "loss",
                     "in": [list(p.shape) for p in parents], "out": list(node.shape),
                     "saved": saved_arrays(vjp), "tag": re.search(r"\[(D[\d.]+)", op.__doc__).group(1)})
    return rows


def activation_std() -> list[dict]:
    (X, y), _ = data(CONFIG)
    x = Tensor(X[np.random.default_rng(CONFIG["predictor_batch_seed"]).permutation(len(y))[:512]])
    rows = []
    for act in CONFIG["acts"]:
        for init in CONFIG["inits"]:
            for depth in CONFIG["depths"]:
                stds = []
                for seed in CONFIG["seeds"]:
                    model = nn.mlp(784, CONFIG["width"], depth, 10, act=act, init=init, rng=np.random.default_rng(seed))
                    probe = probes.ActivationProbe(model)
                    with no_grad():
                        model(x)
                    stds.append(probe.summary()["std"])
                geo = np.exp(np.mean(np.log(np.maximum(stds, 1e-300)), axis=0))
                rows.append({"act": act, "init": init, "depth": depth, "act_std": geo.tolist()})
    return rows


def im2col_demo(n: int = 5, k: int = 3) -> dict:
    x = np.ones((1, 1, n, n))
    cols = im2col(x, k, k)
    return {"input": n, "kernel": k, "cols_shape": list(cols.shape[1:]), "output": int(cols.shape[2] ** 0.5),
            "windows_per_pixel": col2im(np.ones_like(cols), x.shape, k, k)[0, 0].astype(int).tolist()}


def main():
    evalkit.write_fragment("MACHINE", {
        "title": "Backprop Machine data: the real tape, saved arrays, activation statistics and im2col shapes",
        "config": {"batch": CONFIG["batch"], "width": CONFIG["width"], "seeds": CONFIG["seeds"], "probe_images": 512},
        "tables": {"tape": {a: tape(a) for a in CONFIG["acts"]}, "activations": activation_std(), "im2col": im2col_demo()},
    }, common.OUT)


if __name__ == "__main__":
    main()
