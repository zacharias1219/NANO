"""Post-hoc robustness checks on E2 (docs/DEVIATIONS.md D-08). Reads results/E2.json; trains nothing.

E2's registered interval resamples runs. Seeds of one cell almost always agree, so runs are not
independent and that interval is too narrow. Here every interval resamples whole cells. The registered
verdict is not changed by this file; it is reported next to it.
"""
from __future__ import annotations

from experiments import common  # noqa: I001

import json
import math

import numpy as np

import evalkit
from experiments.trainability import TRAIN_THRESHOLD


def main():
    E2 = json.loads((common.OUT / "E2.json").read_text())
    runs, cells = E2["tables"]["runs"], E2["tables"]["cells"]
    key = lambda r: (r["act"], r["init"], r["depth"])
    cell = np.array(["|".join(map(str, key(r))) for r in runs])
    fail = np.array([not r["trains"] for r in runs])
    loss = np.array([float(r["final_loss"]) for r in runs])
    first = {key(c): -math.log10(max(c["grad_norms_mean"][0], 1e-300)) for c in cells}
    scores = {"abs_r": np.array([abs(r["r"]) for r in runs]), "depth": np.array([float(r["depth"]) for r in runs]),
              "x1": np.array([first[key(r)] for r in runs])}
    boot = lambda stat, *a, seed: evalkit.bootstrap_stat(stat, *a, clusters=cell, seed=seed)

    metrics = {f"auc_{k}_clustered": boot(evalkit.auc, s, fail, seed=i) for i, (k, s) in enumerate(scores.items())}
    diff = lambda a, b, y: evalkit.auc(a, y) - evalkit.auc(b, y)
    metrics["auc_abs_r_minus_depth"] = boot(diff, scores["abs_r"], scores["depth"], fail, seed=3)
    metrics["auc_x1_minus_depth"] = boot(diff, scores["x1"], scores["depth"], fail, seed=4)
    metrics["spearman_abs_r_clustered"] = boot(evalkit.spearman, scores["abs_r"], np.minimum(loss, 1e300), seed=5)
    registered = E2["metrics"]["auc_absr_predicts_failure"]["ci"]
    metrics["registered_auc_ci_width"] = evalkit.metric(registered[1] - registered[0])

    by_act = [{"act": a, "n": int(m.sum()), **{k: evalkit.auc(s[m], fail[m]) for k, s in scores.items()}}
              for a in E2["config"]["acts"] for m in [np.array([r["act"] == a for r in runs])]]
    thresholds = [{"fraction_of_chance": q, "runs_that_train": int((loss <= q * math.log(10)).sum()),
                   **{k: evalkit.auc(s, loss > q * math.log(10)) for k, s in scores.items()}}
                  for q in (0.1, 0.25, 0.5, 0.75, 0.9)]
    mixed = sum(0 < fail[cell == c].mean() < 1 for c in np.unique(cell))
    lo = metrics["auc_abs_r_clustered"]["ci"][0]
    evalkit.write_fragment("E2_ROBUSTNESS", {
        "title": "E2 robustness (post hoc): cell-clustered intervals, a depth baseline, other thresholds",
        "config": {"train_threshold_loss": TRAIN_THRESHOLD, "registered_verdict": E2["verdict"]},
        "metrics": metrics, "beats_chance_when_clustered": bool(lo > 0.5),
        "tables": {"by_activation": by_act, "threshold_sensitivity": thresholds,
                   "cells_with_mixed_outcome": mixed, "n_cells": len(np.unique(cell))},
        "notes": ["Post hoc: run after E2 was published. The registered verdict is unchanged.",
                  "x1 uses the cell's geometric-mean first-layer norm, so it can differ slightly from E2's run-level X1."],
    }, common.OUT)
    for k, m in metrics.items():
        print(f"{k:28s} {m['value']:.3f} {m.get('ci')}")
    for t in thresholds:
        print(t)


if __name__ == "__main__":
    main()
