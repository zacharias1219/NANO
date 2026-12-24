"""Formatting and prose shared by the Markdown report (build.py) and the website (build_page.py).

Every number, depth and claim here is derived from results.json. If a conclusion depends on the data,
the sentence is chosen by the data. Text is Markdown; build_page.py converts it.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = "https://github.com/zacharias1219/NANO"
INIT = {"small": "small normal", "xavier": "Xavier", "he": "He"}
ACT = {"sigmoid": "sigmoid", "tanh": "tanh", "relu": "ReLU"}


def load(path: Path | None = None) -> dict:
    return json.loads((path or HERE / "results.json").read_text())


# ------------------------------------------------------------------------------------ formatting
def sci(x, digits: int = 2, markup: bool = False) -> str:
    m, e = f"{x:.{digits}e}".split("e")
    return f"{m}×10<sup>{int(e)}</sup>" if markup else f"{m}e{int(e)}"


def num(x, digits: int = 2, markup: bool = False) -> str:
    """Integers with separators, tiny and huge values in scientific notation, the rest with fixed decimals."""
    if x is None:
        return "n/a"
    if isinstance(x, str):
        return {"inf": "∞", "-inf": "-∞", "nan": "NaN"}.get(x, x)
    if isinstance(x, bool):
        return "yes" if x else "no"
    if not math.isfinite(x):
        return "NaN" if math.isnan(x) else ("∞" if x > 0 else "-∞")
    if x == 0:
        return "0"
    if float(x).is_integer() and abs(x) < 1e5:
        return f"{int(x):,}"
    if abs(x) < 1e-3 or abs(x) >= 1e5:
        return sci(x, digits, markup)
    return f"{x:,.{max(digits, 3) if abs(x) < 1 else digits}f}"


def stat(x) -> str:
    """A statistic such as an AUC: always three decimals."""
    return "n/a" if x is None or isinstance(x, str) else f"{x:.3f}"


def ci(m, unit: str = "") -> str:
    if not m or m.get("value") is None:
        return "n/a"
    fmt = (lambda v: f"{100 * v:+.2f}") if unit == "pp" else (lambda v: f"{v:+.0f}") if unit == "steps" else stat
    tail = {"pp": " pp", "steps": ""}.get(unit, "")
    return f"{fmt(m['value'])}{tail}" + (f" [{fmt(m['ci'][0])}, {fmt(m['ci'][1])}]" if m.get("ci") else "")


def iqr(m, digits: int = 2) -> str:
    return f"{num(m['value'], digits)} [{num(m['iqr'][0], digits)}, {num(m['iqr'][1], digits)}]"


def listing(items) -> str:
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


# ---------------------------------------------------------------------------------- facts from E2
def cells_of(E2, act, init) -> list[dict]:
    return sorted((c for c in E2["tables"]["cells"] if c["act"] == act and c["init"] == init), key=lambda c: c["depth"])


def deepest(E2, act, init) -> int | None:
    """Deepest tested depth at which a majority of seeds train."""
    return max((c["depth"] for c in cells_of(E2, act, init) if c["frac_train"] > 0.5), default=None)


def lr_winners(E2, act, init) -> str:
    return " · ".join(num(c["best_lr"]) for c in cells_of(E2, act, init))


def e2_meaning(X) -> str:
    E2, rob = X["E2"], X["E2_ROBUSTNESS"]
    m, r, C = E2["metrics"], rob["metrics"], E2["config"]
    tau, runs = m["h1_threshold_tau"]["value"], E2["tables"]["runs"]
    failed = [x for x in runs if not x["trains"]]
    caught = lambda act: (sum(abs(x["r"]) > tau for x in failed if x["act"] == act), sum(x["act"] == act for x in failed))
    sc, sn = caught("sigmoid")
    other = [caught(a) for a in C["acts"] if a != "sigmoid"]
    oc, on = sum(a for a, _ in other), sum(b for _, b in other)
    deep = lambda act: "; ".join(f"{INIT[i]} {deepest(E2, act, i) or 'none'}" for i in C["inits"])
    clustered, lo = r["auc_abs_r_clustered"], r["auc_abs_r_clustered"]["ci"][0]
    chance = ("still excludes" if lo > 0.5 else "includes")
    weaker = ("So the registered verdict holds, but the evidence for it is weak: with cells as the unit, |r| cannot be "
              "told apart from chance." if lo <= 0.5 else "The verdict survives the stricter interval.")
    d = r["auc_abs_r_minus_depth"]
    versus = ("not a separated difference" if d["ci"][0] <= 0 <= d["ci"][1] else "a separated difference")
    return f"""**What this means.** The step-0 ratio r detects one way of failing and is blind to another.

* **It sees gradients that decay across the network.** The fitted rule catches {sc} of {sn} failing sigmoid runs. There r falls
  linearly with depth, as derivation D12 predicts: σ′ ≤ 1/4 keeps the backward gain below one for all three inits.
* **It misses gradients that are tiny everywhere.** It catches {oc} of the {on} failing tanh and ReLU runs. With small init, or
  Xavier under deep ReLU, the forward signal dies as well. The first and last layers starve together, the common factor
  cancels, and r stays near 0. The gradient-norm figure shows these cells as flat lines that sit many orders of magnitude low.

**How strong is the evidence?** Weaker than the registered interval suggests. Seeds of a cell almost always agree
({rob['tables']['n_cells'] - rob['tables']['cells_with_mixed_outcome']} of {rob['tables']['n_cells']} cells were unanimous), so
{len(runs)} runs carry roughly {rob['tables']['n_cells']} independent observations. Resampling whole cells instead of runs, the
interval for the AUC of |r| becomes {ci(clustered)}, which {chance} 0.5. {weaker} Depth alone, which needs no
backward pass, scores {ci(r['auc_depth_clustered'])}; |r| minus depth is {ci(d)}, {versus}. These checks were added after publication and are
logged as D-08. They do not depend on the cut-off that defines "trains": moving it from 10% to 90% of chance loss keeps the
AUC of |r| between {stat(min(t['abs_r'] for t in rob['tables']['threshold_sensitivity']))} and
{stat(max(t['abs_r'] for t in rob['tables']['threshold_sensitivity']))}.

**What buys depth** is an init matched to the activation. Deepest network that trains for most seeds, by init:
sigmoid ({deep('sigmoid')}), tanh ({deep('tanh')}), ReLU ({deep('relu')}). {max(C['depths'])} was the deepest tested.

**Exploratory.** The absolute first-layer gradient norm (X1) keeps the factor that cancels in r and separates training from
failing cells with a cell-clustered AUC of {ci(r['auc_x1_clustered'])}. X1 was chosen after the pilot, so this is a hypothesis.
E7 tests it on new data.

**Limits.** One width ({C['width']}), one dataset (a {C['n_train']:,}-image MNIST subset), SGD with momentum, {C['steps']:,} steps.
"Fails" means "fails within this budget at the best of {len(C['lr_grid'])} learning rates". Labels describe the end state: "dead
ReLUs" in a small-init network may be a result of the collapse, not its cause."""


def replication_note(X, records: dict) -> str:
    c = records.get("CI_REPLICATIONS")
    if not c:
        return ""
    a = c["ranges"]["auc_absr_predicts_failure"]
    t = c["ranges"]["fraction_runs_train"]
    return (f"**Replication on other machines.** GitHub's weekly job has recomputed all {X['E2']['n_runs']} runs from scratch "
            f"{c['n_runs']} times on whatever CPU it was given. The verdict was the same {c['same_verdict']} times out of "
            f"{c['n_runs']}. The numbers move a little: a few borderline deep networks train on one CPU and not on another, "
            f"because rounding differs. The AUC of |r| ranged from {stat(a['min'])} to {stat(a['max'])}, and the fraction of runs that "
            f"train from {stat(t['min'])} to {stat(t['max'])}. Results are bit-for-bit repeatable on one machine, not across machines.")


def e7_meaning(X) -> str:
    E = X["E7"]
    m, t, C = E["metrics"], E["tables"], E["config"]
    gain, rule = m["auc_x1_minus_depth"], m["transferred_rule_balanced_accuracy"]
    miss = [e for e in t["transferred_rule_errors"] if e["kind"] == "missed failure"]
    false = [e for e in t["transferred_rule_errors"] if e["kind"] == "false alarm"]
    where = lambda es: listing(sorted({f"{ACT[a]} / {INIT[i]}" for a, i, *_ in (e["cell"].split("|") for e in es)})) if es else ""
    beats = "beats" if gain["ci"][0] > 0 else "is not separated from"
    errors = [f"{len(miss)} failures it missed ({where(miss)})"] if miss else ["no missed failures"]
    errors.append(f"{len(false)} false alarms ({where(false)})" if false else "no false alarms")
    return f"""X1 {beats} the free baseline, depth, by {ci(gain)} in AUC. The threshold fitted on E2 (MNIST, width 128) was applied
unchanged to {C['dataset'].title()}-MNIST at widths {listing(map(str, C['widths']))} and reached a balanced accuracy of {ci(rule)}. Its mistakes on
{len(t['runs'])} runs: {errors[0]} and {errors[1]}. The E2 predictor |r| scored {ci(m['auc_abs_r'])} on the same runs.

**Why it works, and when it cannot.** X1 is the size of the update the first layer is about to receive. If that is
vanishingly small at step 0, SGD cannot move the layer within the budget, whatever the reason. It says nothing about
networks whose gradients look healthy at step 0 and which fail later."""


def e3_meaning(X) -> str:
    E = X["E3"]
    t = E["tables"]
    con = {(c["factor"], c["level"]): c for c in t["contrasts"]}
    mean = lambda init, sched: sum(r["test_acc"]["value"] for r in t["configs"] if r["init"] == init and r["schedule"] == sched) / \
        sum(1 for r in t["configs"] if r["init"] == init and r["schedule"] == sched)
    cost = {i: 100 * (mean(i, "cosine") - mean(i, "constant")) for i in E["config"]["inits"]}
    sep = sorted((c for c in t["contrasts"] if c["separated"]), key=lambda c: -abs(c["acc_diff"]["value"]))
    unsep = [f"{c['level']} vs {c['reference']}" for c in t["contrasts"] if not c["separated"]]
    ranked = "; ".join(f"{c['level'].replace('_', ' ')} vs {c['reference']} {100 * c['acc_diff']['value']:+.2f}" for c in sep)
    steps = con[("init", "small")]["steps_diff_seed_cluster"]
    return f"""**What actually mattered.** Separated differences in test accuracy, in percentage points, largest first: {ranked}.
{"Not separated: " + listing(unsep) + "." if unsep else ""}

Initialisation dominates. Small init also needs {ci(steps, 'steps')} more steps than He to reach the target loss, and it interacts with
the schedule: cosine decay changes accuracy by {cost['small']:+.2f} points under small init but {cost['he']:+.2f} under He. The network starts
slowly and the learning rate has decayed before it recovers. All of this is specific to a {E['config']['steps']:,}-step budget and one
fixed learning rate per optimizer."""


def f3_sentence(F3) -> str:
    res = F3["results"]
    total = len(next(iter(res.values()))["traces"])
    worst = max((r for r in res.items() if r[1]["dead_final"].get("value") is not None), key=lambda r: r[1]["dead_final"]["value"])
    all_nan = [lr for lr, r in res.items() if r["diverged_seeds"] == total]
    alive = total - worst[1]["diverged_seeds"]
    s = (f"At a learning rate of {worst[0]}, {worst[1]['diverged_seeds']} of {total} seeds diverge to NaN. In the {alive} that "
         f"survive{'s' if alive == 1 else ''}, {100 * worst[1]['dead_final']['value']:.0f}% of the units in the worst layer are dead by the end, "
         "and the network trains on what is left.")
    return s + (f" At {listing(all_nan)} every seed diverges." if all_nan else "")


def f2_sentence(F2) -> str:
    a, b = F2["float32"], F2["float64"]
    n = lambda x: f"{x:.0f}"
    return (f"The textbook explanation is that e^z overflows. Measured, two other things break first. The gradient becomes NaN once the "
            f"largest |logit| reaches {n(a['gradient_breaks_at'])} in float32 ({n(b['gradient_breaks_at'])} in float64), because the backward "
            f"of a division squares the denominator Σe^z. The loss becomes infinite at {n(a['loss_breaks_at'])} ({n(b['loss_breaks_at'])}), "
            f"because the true class's probability underflows to 0. e^z itself overflows only at {n(a['exp_overflows_at'])} "
            f"({n(b['exp_overflows_at'])}). The fused, max-shifted op stays finite at every scale tested (derivation D7.2).")


TRADEOFFS = [  # decision, chosen, rejected, why (docs/DECISIONS.md holds the full log)
    ("Graph", "dynamic tape", "static graph", "easier to read and debug; matches PyTorch"),
    ("Convolution", "im2col + matmul, checked by a naive loop", "direct loops only; FFT", "reuses the tested matmul backward"),
    ("Cross entropy", "fused, max-shifted", "softmax → log → NLL", "stable, and the backward is p − onehot"),
    ("Broadcasting", "one central `unbroadcast`", "per-op handling", "broadcast bugs are the most common; one place to test hard"),
    ("Verification", "float64", "float32", "float32 rounding makes long-run parity unfalsifiable"),
    ("New ops", "`@op` function returning `(out, vjp)`", "a class per op", "ten lines per op, and the bug hunt can swap one"),
    ("Oracle", "PyTorch, in tests only", "a home-made reference", "accepted by readers; `nano/` stays pure NumPy"),
]
