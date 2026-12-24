"""Render report/REPORT.md (and the results block in README.md) from report/results.json.

    python report/build.py                       # the published report
    python report/build.py <results.json> <dir>  # any other results file, written to <dir>/REPORT.md

Each section is a function returning Markdown. report/build_page.py renders the same functions as HTML,
so the report and the website cannot say different things.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import content as c  # noqa: E402
from content import ci, iqr, num, stat  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def table(header: list[str], rows: list[list]) -> str:
    line = lambda cells: "| " + " | ".join(str(x) for x in cells) + " |"
    return "\n".join([line(header), "|" + "---|" * len(header), *map(line, rows)])


def fig(path: str, caption: str) -> str:
    return f"![{caption}]({path})"


def fold(summary: str, body: str) -> str:
    return f'<details markdown="1"><summary>{summary}</summary>\n\n{body}\n\n</details>'


class Report:
    """All sections over one results.json. ``records`` holds results/*.json bookkeeping files."""

    def __init__(self, results: dict, records: dict | None = None):
        self.R, self.X = results, results["experiments"]
        self.records = records or {}

    def metric(self, exp: str, key: str):
        return self.X[exp]["metrics"][key]["value"]

    # -------------------------------------------------------------------------------- front matter
    def status(self, a: dict) -> str:
        return {True: "pass", False: "**FAIL**", None: "not verifiable here"}[a["pass"]]

    def measured(self, key: str, a: dict) -> str:
        v = a["value"]
        if key == "A8":
            order = {True: "in that order", False: "NOT in that order", None: "order unverified (shallow clone)"}[v["ordered"]]
            return (f"plan `{v['preregistration_commit']}`, freeze `{v['config_freeze_commit']}`, first result "
                    f"`{v['first_result_commit']}`: {order}")
        if key == "A10":
            parts = []
            if "clean_clone_commit" in v:
                parts.append(f"clean clone of `{v['clean_clone_commit']}`: E2, E3, E4 "
                             + ("identical" if v["clean_clone_identical"] else "DIFFERENT"))
            if "ci_reruns_same_verdict" in v:
                parts.append(f"GitHub reruns with the same E2 verdict: {v['ci_reruns_same_verdict']}")
            if v.get("from_clean_clone"):
                parts.append("this build started from a clean clone")
            return "; ".join(parts) or "not run"
        return num(v) if not isinstance(v, str) else v

    def criteria(self) -> str:
        A = self.R["acceptance"]
        rows = [[k, a["criterion"], a["threshold"], self.measured(k, a), self.status(a), f"`{a['checked_by']}`"]
                for k, a in A.items()]
        return f"""## Acceptance criteria

{sum(a['pass'] is True for a in A.values())} of {len(A)} pass. Each row is evaluated by a script.

{table(["ID", "Criterion", "Threshold", "Measured", "Result", "Checked by"], rows)}
"""

    def problem(self) -> str:
        return """## Problem and architecture

A from-scratch autodiff engine is the most common ML portfolio project, so the default assumption is that it is a tutorial copy.
Three weaknesses make typical clones unconvincing. A falling loss curve proves nothing about gradients. "Matches PyTorch" in
float32 over a long run is either false or unfalsifiable. And vanishing gradients are mentioned, never measured.

**There is no portfolio-grade reference that builds backprop from scratch, proves it correct under a stated and falsifiable
precision contract, and uses it to answer a measurable question about trainability.** Nano is an attempt at one.

```mermaid
flowchart TB
  torch["PyTorch (oracle, dev only)"] -.-> tests["tests/"]
  torch -.-> exps["experiments/"]
  subgraph nano["nano/ : pure NumPy, under 1500 lines"]
    tensor["tensor.py: Tensor, tape, backward"]
    ops["ops.py: ops, fused softmax-CE"]
    conv["conv.py: im2col conv, maxpool"]
    nn["nn.py, init.py: layers, inits"]
    opt["optim.py, sched.py: optimizers, schedules"]
    gc["gradcheck.py, probes.py: first bad op, grad norms"]
  end
  tests --> nano
  exps --> nano
  exps -->|write| results["results.json (evalkit schema)"]
  results --> report["report/ and the website"]
  results --> machine["machine/ (Backprop Machine)"]
```

Nothing in `nano/` imports PyTorch. Tests and experiments compare against it, experiments write `results.json`, and everything a
reader sees is rendered from that file.
"""

    # -------------------------------------------------------------------------------- experiments
    def parity(self) -> str:
        E = self.X["E1"]
        runs, ops, steps = E["tables"]["runs"], E["tables"]["ops"], E["config"]["run_steps"]
        rows = []
        for s, name in (("mlp_mnist", "MLP, MNIST"), ("cnn_mnist", "CNN, MNIST"), ("cnn_fashion", "CNN, Fashion-MNIST")):
            a, b, d = runs[f"{s}_float64"], runs[f"{s}_float32"], runs[f"{s}_f32_vs_f64"]
            rows.append([name, num(a["one_step_param_abs"]), num(a["run_loss_abs_max"]), num(b["run_loss_abs_max"]),
                         num(d["run_loss_abs_max"]), f"{100 * a['test_acc_after_run']:.1f}%"])
        op_rows = [[f"`{r['case']}`", *(num(r[k]) for k in ("fd_rel_err", "torch64_out", "torch64_grad", "torch32_grad"))]
                   for r in ops]
        return f"""## Parity with PyTorch: float64 against float32 (E1)

Nano and PyTorch start from identical weights, see identical batches and take {steps} SGD-momentum steps on one thread. In float64
the worst one-step parameter difference is {num(self.metric('E1', 'A3_one_step_param_abs_f64'))} and the worst loss difference in
{steps} steps is {num(self.metric('E1', 'A4_run_loss_abs_max_f64'))}. In float32 the same runs drift by up to
{num(self.metric('E1', 'float32_run_loss_abs_max'))}. That drift is what a float32 "matches PyTorch" claim has to live with, so it is shown.

{table(["Setup", "float64: 1-step param diff", "float64: max loss diff", "float32: max loss diff", "Nano float32 vs float64",
        "test accuracy after the run"], rows)}

{fig(E['figures'][0], "Loss difference per step (dots) and worst so far (line). float64 stays at rounding level; float32 drifts.")}

**Every op.** Largest relative gradient error over {ops[0]['n_seeds']} random draws, against finite differences (worst
{num(self.metric('E1', 'A1_max_fd_rel_err'))}) and against PyTorch (worst {num(self.metric('E1', 'A2_max_torch_rel_err_f64'))} in float64).

{fig(E['figures'][1], "Gradient error of every op case against two independent oracles.")}

{fold(f"All {len(ops)} op cases, with numbers", table(["Op case", "vs finite differences", "PyTorch output, float64",
      "PyTorch gradient, float64", "PyTorch gradient, float32"], op_rows))}
"""

    def gradcheck(self) -> str:
        E4, E6 = self.X["E4"], self.X["E6"]
        bugs, m, h = E4["tables"]["bugs"], E6["metrics"], E6["config"]["gradcheck_h"]
        rows = [[b["bug"], b["description"], f"`{b['expected']}`" if b["expected"] else "none",
                 f"`{b['named']}`" if b["named"] else "none", num(b["whole_model_rel_err"]), "yes" if b["located"] else "**no**"]
                for b in bugs]
        n = E4["metrics"]["bugs_located"]
        return f"""## The bug hunt and the finite-difference curve (E4, E6)

**Bug hunt.** Five silent bugs are injected one at a time. Every shape stays correct, so the model still trains. A whole-model
gradient check sees *that* something is wrong, not *where*. The layerwise checker re-runs each tape node on its own against finite
differences, in execution order, and names the first that disagrees. It located **{int(n['value'])} of {n['n']}**, and the bug-free
control passes every op.

{table(["Bug", "Injected defect", "Expected", "Checker names", "Whole-model error", "Located"], rows)}

{fold("Checker output for B3, the off-by-one in col2im", "```" + chr(10) + E4['tables']['reports']['B3'] + chr(10) + "```")}

**Step size.** Central differences trade truncation error (h²) against rounding error (ε/h), so the error is U-shaped with its minimum
near h* = (3ε)^(1/3) (derivation D11). Measured best h, geometric mean over the {m['best_h_float64_geomean']['n']} curved op cases:
{num(m['best_h_float64_geomean']['value'])} in float64 (theory {num(m['theory_h_float64']['value'])}) and
{num(m['best_h_float32_geomean']['value'])} in float32 (theory {num(m['theory_h_float32']['value'])}). The gradient checks use h = {num(h, 0)},
read off this curve, where the worst op error is {num(m['max_err_at_default_h']['value'])}. Ops that are linear in their input have no
truncation term and no U.

{fig(E6['figures'][0], "The U-curve for the curved ops, plus two linear ones. Dots mark the best h per op.")}

{fold("The same curve for every op case", fig(E6['figures'][1], "One panel per op case, float64 and float32."))}
"""

    def e2(self, phase: str | None = None) -> str:
        E = self.X["E2"]
        m, t, C = E["metrics"], E["tables"], E["config"]
        held = m["h1_heldout_balanced_accuracy"]
        rows = []
        for act in C["acts"]:
            for init in C["inits"]:
                cs = c.cells_of(E, act, init)
                rows.append([c.ACT[act], c.INIT[init], " · ".join(f"{x['n_train']}/{x['n_seeds']}" for x in cs),
                             " · ".join(f"{x['r_mean']:.1f}" for x in cs), c.lr_winners(E, act, init)])
        depths = " · ".join(map(str, C["depths"]))
        fails = [[x["cell"], f"{x['failed_seeds']}/{len(C['seeds'])}", ", ".join(f"{k} ({v})" for k, v in x["causes"].items()),
                  num(x["r_mean"]), num(x["final_loss_median"])] for x in t["failures"]]
        causes = "; ".join(f"{k} {v}" for k, v in sorted(t["failure_cause_totals"].items(), key=lambda kv: -kv[1]))
        return f"""## Trainability, pre-registered (E2)

**Question.** At what depth does each (activation, init) pair stop training, and does the step-0 gradient-norm ratio
r = log10(‖∂L/∂W_first‖ / ‖∂L/∂W_last‖) predict that failure?

The hypothesis, the definition of "trains", the predictor, the analysis and the decision rule were
[committed before the first run](../docs/PREREGISTRATION_E2.md). The step budget and learning rates were fixed after a pilot on a seed
that is not in the study, and committed before the sweep. [Deviations are logged](../docs/DEVIATIONS.md). {E['n_runs']} runs:
{len(C['depths'])} depths × {len(C['acts'])} activations × {len(C['inits'])} inits × {len(C['seeds'])} seeds × {len(C['lr_grid'])} learning
rates, {num(E['runtime_s'] / 3600, 1)} CPU-hours.

### Registered result: H1 is {E['verdict']}

{table(["Pre-registered statistic", "Estimate [95% CI]"], [
    [f"AUC of abs(r) for predicting failure, {m['auc_absr_predicts_failure']['n']} runs", ci(m['auc_absr_predicts_failure'])],
    ["Spearman correlation of abs(r) with final loss", ci(m['spearman_absr_vs_final_loss'])],
    [f"Held-out accuracy of “fail if abs(r) > {stat(m['h1_threshold_tau']['value'])}”, seeds 3 and 4", ci(m['h1_heldout_accuracy'])],
    ["Held-out balanced accuracy", ci(held)],
    ["Fraction of (cell, seed) runs that train", ci(m['fraction_runs_train'])]])}

The rule, fixed in advance: *confirmed* needs an AUC lower bound of at least 0.75 and held-out balanced accuracy of at least 0.80;
*partially confirmed* needs a lower bound above 0.5; otherwise *null*.

{c.e2_meaning(self.X)}

{c.replication_note(self.X, self.records)}

### Phase diagram

{phase or fig('figures/e2_phase_diagram.png', "Fraction of 5 seeds that train, best of three learning rates per seed.")}

{table(["Activation", "Init", f"Seeds that train at depth {depths}", "Mean r at the same depths", "Learning rate that won"], rows)}

### Gradient norms at step 0

{fig('figures/e2_grad_norms.png', "Per-layer gradient norm. Sigmoid slopes down toward the input, which r detects. Small-init tanh and ReLU are flat but very low, which r cannot see.")}

{fold("The same data as heatmaps", fig('figures/e2_grad_heatmap.png', "Depth against layer position. Black is 1e-12 or less."))}

{fig('figures/e2_predictor.png', "Left: ROC of abs(r). Right: r against final loss. Dashed: threshold fitted on seeds 0 to 2. Dotted: the 'trains' line.")}

{fold(f"Every failing cell with its diagnosed cause ({causes})", table(["Cell", "Failed seeds", "Cause (runs)", "Mean r", "Median final loss"], fails))}
"""

    def e7(self) -> str:
        E = self.X.get("E7")
        if not E:
            return ""
        m = E["metrics"]
        return f"""## Does the better predictor hold up? (E7, pre-registered)

E2's exploratory predictor X1, the size of the first layer's gradient, looked much stronger than r. It was picked after seeing pilot data, so
it needed its own test. E7 was [registered and pushed before any study run](../docs/PREREGISTRATION_E7.md): new data, new widths, new depths, new
seeds, a threshold carried over from E2, and a baseline to beat. It goes beyond the original project plan.

### Registered result: X1 is {E['verdict']}

{table(["Statistic (whole cells resampled)", "Estimate [95% CI]", "Needed"], [
    ["AUC of X1 for predicting failure", ci(m['auc_x1']), "lower bound ≥ 0.75"],
    ["AUC of X1 minus AUC of depth", ci(m['auc_x1_minus_depth']), "lower bound > 0"],
    ["Balanced accuracy of the threshold from E2", ci(m['transferred_rule_balanced_accuracy']), "≥ 0.80"],
    ["For context: AUC of depth alone", ci(m['auc_depth']), ""],
    ["For context: AUC of abs(r), E2's predictor", ci(m['auc_abs_r']), ""]])}

{fig('figures/e7_x1_confirm.png', "Left: X1 against final loss with the threshold carried over from E2. Right: the free baseline, depth.")}

{c.e7_meaning(self.X)}
"""

    def e3(self) -> str:
        E = self.X["E3"]
        t, C = E["tables"], E["config"]
        con = [[x["factor"], f"{x['level'].replace('_', ' ')} − {x['reference']}", ci(x["acc_diff"], "pp"),
                ci(x["acc_diff_seed_cluster"], "pp"), "yes" if x["separated"] else "no", ci(x["steps_diff_seed_cluster"], "steps"),
                "yes" if x["steps_separated"] else "no"] for x in t["contrasts"]]
        rows = [[r["optimizer"], r["init"], r["schedule"].replace("_", " "), ci(r["test_acc"]),
                 f"{num(r['steps_to_target']['value'])} [{num(r['steps_to_target']['ci'][0])}, {num(r['steps_to_target']['ci'][1])}]"]
                for r in sorted(t["configs"], key=lambda r: -r["test_acc"]["value"])]
        lrs = ", ".join(f"{k} {num(v['lr'])}" for k, v in C["optimizers"].items())
        return f"""## Optimizers, inits and schedules (E3)

{C['model']} on {num(C['n_train'])} MNIST images, {num(C['steps'])} steps, {len(C['seeds'])} seeds for each of {len(rows)} configurations, accuracy on
{num(C['n_test'])} held-out images. One standard learning rate per optimizer, fixed in advance ({lrs}). A difference is claimed only
if its run-level and its seed-clustered 95% interval both exclude zero.

{c.e3_meaning(self.X)}

{fig(E['figures'][0], "Test accuracy with 95% bootstrap intervals over 5 seeds.")}

{table(["Factor", "Contrast", "Δ accuracy, run pairs", "Δ accuracy, by seed", "Separated", f"Δ steps to loss {C['target_loss']}, by seed",
        "Separated"], con)}

{fold(f"All {len(rows)} configurations", table(["Optimizer", "Init", "Schedule", "Test accuracy [95% CI]",
      f"Median steps to loss {C['target_loss']} [95% CI]"], rows))}
"""

    def failures(self) -> str:
        t = self.X["FAILURES"]["tables"]
        f4 = t["F4"]
        rows = [[lr, ci(r["dead_final"]) if r["dead_final"].get("value") is not None else "none survived",
                 f"{r['diverged_seeds']} of {len(r['traces'])}"] for lr, r in t["F3"]["results"].items()]
        return f"""## Failure gallery

**float32 drift.** See the parity section: float64 stays at rounding level for the whole run, float32 does not.

**Softmax without the max shift.** {c.f2_sentence(t['F2'])}

{fig('figures/f2_softmax_overflow.png', "Where the unshifted softmax breaks, and in what order.")}

**Dead ReLUs.** {c.f3_sentence(t['F3'])}

{table(["Learning rate", "Dead units at the end, worst layer, surviving seeds", "Seeds that hit NaN"], rows)}

{fig('figures/f3_dead_relus.png', "Fraction of dead units during training, one line per seed.")}

**The stable learning rate.** Gradient descent on least squares converges only if lr < 2/λ_max (derivation D10.5), here {num(f4['lr_bound'], 4)}.
Bisection finds the edge at {num(f4['lr_empirical_edge'], 4)}, {100 * f4['relative_gap']:.2f}% away.

{fig('figures/f4_sgd_divergence.png', "One percent below the bound converges, one percent above diverges.")}

**Where finite differences lie.** Within h of a ReLU kink or a max-pool tie, the central difference averages two different slopes and the
check fails on correct code. Gradient checks therefore sample away from kinks, and a test pins this blind spot down.

{fig('figures/f5_fd_kinks.png', "Gradcheck error against distance to the kink or tie.")}

**Every failing E2 cell** is listed with its cause in the E2 section.
"""

    def cost(self) -> str:
        E = self.X["E5"]
        env, conv = E["environment"], E["tables"]["conv"]
        rows = [[b["name"], iqr(b["nano_ms"]), iqr(b["torch_ms"]), f"{b['slowdown']:.1f}×", num(b["flops"] / 1e6, 1),
                 f"{num(b['nano_gflops'], 1)} / {num(b['torch_gflops'], 1)}", f"{num(b['nano_peak_mb'], 1)} / {num(b['torch_peak_mb'], 1)}"]
                for b in E["tables"]["bench"]]
        return f"""## Cost and latency (E5)

One training step on one thread, median [IQR] of {E['config']['repeats']} repeats. {env['cpu']}, {env['cores']} cores, {env.get('ram_gb')} GB RAM,
{env['os']}, NumPy {env['numpy']} with {env['blas']}, PyTorch {env.get('torch')}. Speed is published, not optimised (a non-goal).

{table(["Workload", "Nano ms", "PyTorch ms", "Slowdown", "MFLOP", "GFLOP/s, Nano / PyTorch", "Peak MB, Nano / PyTorch"], rows)}

Turning convolution into one matmul pays: im2col takes {iqr(conv['im2col_ms'])} ms where the naive loop it is verified against takes
{iqr(conv['naive_ms'])} ms ({conv['naive_ms']['n']} repeats), a **{conv['speedup']:.0f}×** speedup ({conv['name']}).
"""

    def design(self) -> str:
        return f"""## Derivations and design choices

Every backward rule is [derived and typeset](derivations/DERIVATIONS.md). Each op's docstring cites its section, and a test checks that the
section exists. The author's handwritten pages go in [derivations/scans/](derivations/scans/README.md).

{table(["Decision", "Chosen", "Rejected", "Why"], [list(r) for r in c.TRADEOFFS])}

The [decision log](../docs/DECISIONS.md) has the rest.
"""

    def reproduce(self) -> str:
        total = sum(e.get("runtime_s", 0) for e in self.X.values()) / 3600
        rec = self.records.get("REPRO")
        proof = ""
        if rec and rec.get("make_repro_succeeded"):
            same = "identical to" if rec["deterministic_results_identical"] else "**different from**"
            wall = f" in {rec['wall_minutes']} minutes" if rec.get("wall_minutes") else ""
            proof = (f"A fresh clone of commit `{rec['clone_commit'][:7]}` ran it end to end{wall}. Its {c.listing(rec['compared'])} numbers are "
                     f"{same} the ones here. Across different CPUs, expect the same verdicts and slightly different numbers (see E2).")
        return f"""## Reproduce everything

```bash
git clone {c.REPO} && cd NANO
make install
make repro          # data, tests, every experiment, results.json, this report
```

{proof}

The experiments take {num(total, 1)} CPU-hours, mostly E2 and E7, which use all cores. `make repro QUICK=1` runs the whole pipeline in minutes
at a reduced size and writes to a separate folder. Datasets are pinned by SHA-256, study seeds are in the repository, and Python, NumPy,
BLAS and PyTorch versions are recorded with every result.
"""

    def markdown(self) -> str:
        env = self.R["environment"]
        head = f"""---
title: "Nano: a NumPy neural engine, verified and then broken on purpose"
---

# Nano: a NumPy neural engine, verified and then broken on purpose

*Generated by `report/build.py` from [`results.json`](results.json), {self.R['generated_at'][:10]}. {env['cpu']}, {env['cores']} cores, Python
{env['python']}, NumPy {env['numpy']}, PyTorch {env.get('torch')} as the oracle. Do not edit by hand.*
"""
        order = [self.criteria, self.problem, self.parity, self.gradcheck, self.e2, self.e7, self.e3, self.design, self.failures,
                 self.cost, self.reproduce]
        return head + "\n" + "\n".join(s() for s in order)

    def readme_block(self) -> str:
        A, E2, rob = self.R["acceptance"], self.X["E2"], self.X["E2_ROBUSTNESS"]["metrics"]
        rows = [[k, a["criterion"], a["threshold"], self.measured(k, a), self.status(a)] for k, a in A.items()]
        e7 = self.X.get("E7")
        lines = ["*Generated by `report/build.py` from `report/results.json`. Do not edit by hand.*", "",
                 f"**{sum(a['pass'] is True for a in A.values())} of {len(A)} acceptance criteria pass.**", "",
                 table(["ID", "Criterion", "Threshold", "Measured", "Result"], rows), "",
                 f"**E2, pre-registered: {E2['verdict']}.** The step-0 gradient-norm ratio predicts failure with AUC "
                 f"{ci(E2['metrics']['auc_absr_predicts_failure'])}. Resampling whole cells, the stricter analysis added later, gives "
                 f"{ci(rob['auc_abs_r_clustered'])}. The ratio sees gradients that decay across a network and misses networks where every "
                 "layer starves equally."]
        if e7:
            m = e7["metrics"]
            lines += ["", f"**E7, pre-registered follow-up: {e7['verdict']}.** The first layer's gradient norm, tested on new data, widths, depths "
                      f"and seeds, scores AUC {ci(m['auc_x1'])} against {ci(m['auc_depth'])} for depth alone."]
        lines += ["", "![E2 phase diagram](report/figures/e2_phase_diagram.png)", "",
                  "![float32 drift](report/figures/e1_float32_drift.png)"]
        return "\n".join(lines)


def with_readme_block(text: str, block: str) -> str:
    a, b = "<!-- results:start -->", "<!-- results:end -->"
    return text[: text.index(a) + len(a)] + "\n" + block + "\n" + text[text.index(b):]


def load_report(results: Path = HERE / "results.json", records_dir: Path = ROOT / "results") -> Report:
    names = [n for n in ("REPRO", "CI_REPLICATIONS") if (records_dir / f"{n}.json").exists()]
    return Report(json.loads(results.read_text()), {n: json.loads((records_dir / f"{n}.json").read_text()) for n in names})


def main():
    if len(sys.argv) == 3:
        out = Path(sys.argv[2])
        (out / "REPORT.md").write_text(load_report(Path(sys.argv[1])).markdown())
        print(f"wrote {out / 'REPORT.md'}")
        return
    rep = load_report()
    (HERE / "REPORT.md").write_text(rep.markdown())
    readme = ROOT / "README.md"
    readme.write_text(with_readme_block(readme.read_text(), rep.readme_block()))
    print(f"wrote {HERE / 'REPORT.md'}")


if __name__ == "__main__":
    main()
