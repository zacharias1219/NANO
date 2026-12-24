"""E7: pre-registered confirmatory test of the X1 predictor (docs/PREREGISTRATION_E7.md).

    python -m experiments.x1_confirm            # sweep (resumable) + analysis
    python -m experiments.x1_confirm --analyze  # analysis only, from cached runs
"""
from __future__ import annotations

from experiments import common  # noqa: I001

import argparse
import json
from pathlib import Path

import numpy as np

import evalkit
from experiments.trainability import TRAIN_THRESHOLD, balanced_accuracy, load_runs, per_seed, sweep

CONFIG = json.loads(Path(__file__).with_name("e7_config.json").read_text())
CACHE = common.RAW / ("e7_quick" if common.QUICK else "e7")
if common.QUICK:
    CONFIG = {**CONFIG, "depths": [3, 12], "widths": [32], "seeds": [99], "steps": 60}


def collect_seeds() -> list[dict]:
    return [{**s, "width": w} for w in CONFIG["widths"] for s in per_seed(load_runs(CACHE / f"w{w}"))]


def analyze() -> dict:
    S = collect_seeds()
    cell = np.array([f"{s['act']}|{s['init']}|{s['depth']}|{s['width']}" for s in S])
    fail = np.array([not s["trains"] for s in S])
    x1 = np.array([-np.log10(max(s["grad_norms"][0], 1e-300)) for s in S])
    depth, absr = np.array([s["depth"] for s in S]), np.array([abs(s["r"]) for s in S])
    boot = lambda stat, *a, seed: evalkit.bootstrap_stat(stat, *a, clusters=cell, seed=seed)
    auc = boot(evalkit.auc, x1, fail, seed=0)
    gain = boot(lambda a, b, y: evalkit.auc(a, y) - evalkit.auc(b, y), x1, depth, fail, seed=1)
    rule = boot(balanced_accuracy, x1 > CONFIG["tau_x1_from_e2"], fail, seed=2)
    if not np.isfinite(auc["value"]) or auc["ci"][0] < 0.75:
        verdict = "not confirmed"
    elif gain["ci"][0] > 0 and rule["value"] >= 0.80:
        verdict = "confirmed"
    else:
        verdict = "partially confirmed"
    within = {}
    for name, labels in (("act", [s["act"] for s in S]), ("width", [s["width"] for s in S])):
        for v in dict.fromkeys(labels):
            m = np.array([lab == v for lab in labels])
            within[f"{name}={v}"] = {"x1": evalkit.auc(x1[m], fail[m]), "depth": evalkit.auc(depth[m], fail[m]),
                                     "abs_r": evalkit.auc(absr[m], fail[m]), "n": int(m.sum())}
    cells = []
    for c in dict.fromkeys(cell):
        i = np.flatnonzero(cell == c)
        s = S[i[0]]
        cells.append({"act": s["act"], "init": s["init"], "depth": s["depth"], "width": s["width"],
                      "n_seeds": len(i), "n_train": int((~fail[i]).sum()), "x1_mean": float(x1[i].mean()),
                      "r_mean": float(np.mean([S[k]["r"] for k in i])),
                      "final_loss_median": float(np.median([S[k]["final_loss"] for k in i]))})
    pred = x1 > CONFIG["tau_x1_from_e2"]
    wrong = [{"cell": str(cell[i]), "seed": S[i]["seed"], "x1": float(x1[i]), "trains": bool(~fail[i]),
              "kind": "missed failure" if fail[i] else "false alarm"} for i in np.flatnonzero(pred != fail)]
    return {
        "title": "E7 confirmatory test of X1, the first-layer gradient norm (pre-registered)",
        "config": {**CONFIG, "train_threshold_loss": TRAIN_THRESHOLD, "preregistration": "docs/PREREGISTRATION_E7.md"},
        "verdict": verdict,
        "metrics": {"auc_x1": auc, "auc_x1_minus_depth": gain, "transferred_rule_balanced_accuracy": rule,
                    "auc_depth": boot(evalkit.auc, depth, fail, seed=3), "auc_abs_r": boot(evalkit.auc, absr, fail, seed=4),
                    "fraction_runs_train": evalkit.metric(float(np.mean(~fail)), n=len(fail))},
        "tables": {"cells": cells, "within": within, "transferred_rule_errors": wrong,
                   "runs": [{**{k: s[k] for k in ("act", "init", "depth", "width", "seed", "r", "final_loss", "trains", "best_lr")},
                             "x1": float(v)} for s, v in zip(S, x1)]},
        "figures": [] if common.QUICK else [figure(S, x1, fail)],
        "runtime_s": float(sum(r["seconds"] for w in CONFIG["widths"] for r in load_runs(CACHE / f"w{w}"))),
        "notes": ["Every interval resamples whole cells.", "Extension beyond the PRD (docs/DEVIATIONS.md D-09)."]
                 + (["QUICK mode: reduced grid, NOT the published study."] if common.QUICK else []),
    }


def figure(S, x1, fail) -> str:
    plt = common.plt()
    rng = np.random.default_rng(0)
    loss = np.array([min(s["final_loss"], 5.0) for s in S])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, xs, label in ((axes[0], x1, "X1 = -log10 ||dL/dW_1|| at step 0"),
                          (axes[1], np.array([s["depth"] for s in S]) * np.exp(rng.normal(0, 0.05, len(S))),
                           "hidden layers (jittered): the free baseline")):
        for act in CONFIG["acts"]:
            m = np.array([s["act"] == act for s in S])
            ax.scatter(np.maximum(xs[m], 0.3) if ax is axes[0] else xs[m], loss[m], s=18, alpha=0.75,
                       color=common.PALETTE[act], label=act)
        ax.axhline(TRAIN_THRESHOLD, color="k", lw=0.8, ls=":")
        ax.set_xscale("log")
        ax.set_xlabel(label)
    axes[0].axvline(CONFIG["tau_x1_from_e2"], color="k", lw=1, ls="--")
    axes[0].text(CONFIG["tau_x1_from_e2"] * 1.08, 0.12, "threshold from E2", fontsize=8)
    axes[0].set_ylabel("final training loss")
    axes[0].legend(fontsize=8, loc="center right")
    fig.suptitle("E7: Fashion-MNIST, widths 32 and 96, depths and seeds not used in E2", y=1.02)
    return common.save(fig, "e7_x1_confirm.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyze", action="store_true")
    if not ap.parse_args().analyze:
        jobs = [(a, i, d, s, lr) for a in CONFIG["acts"] for i in CONFIG["inits"] for d in CONFIG["depths"]
                for s in CONFIG["seeds"] for lr in CONFIG["lr_grid"]]
        for w in CONFIG["widths"]:
            sweep(jobs, CONFIG["steps"], CACHE / f"w{w}", {**CONFIG, "width": w})
    out = analyze()
    for k, v in out["metrics"].items():
        print(f"{k:38s} {v['value']:.3f} {v.get('ci')}")
    print("verdict:", out["verdict"])
    evalkit.write_fragment("E7", out, common.OUT)


if __name__ == "__main__":
    main()
