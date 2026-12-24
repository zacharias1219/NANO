"""Merge results/*.json into report/results.json and evaluate acceptance criteria A1-A10.

    python -m experiments.collect           # write report/results.json
    python -m experiments.collect --check   # gate: exit 1 if a recorded criterion failed
"""
from __future__ import annotations

from experiments import common  # noqa: I001

import argparse
import json
import os
import sys

import evalkit
from experiments import provenance

ROOT = common.ROOT
EXPECTED = ["E1", "E2", "E3", "E4", "E5", "E6", "FAILURES"]


def num(x) -> float:
    return float(x)


def frag(frags, eid, *path):
    d = frags.get(eid)
    for p in path:
        if d is None:
            return None
        d = d.get(p)
    return d


def criterion(text, threshold, value, ok, by) -> dict:
    return {"criterion": text, "threshold": threshold, "value": value, "pass": ok, "checked_by": by}


def acceptance(frags: dict) -> dict:
    sys.path.insert(0, str(ROOT))
    from tests.test_conv import GEOMETRIES, im2col_vs_naive
    from tests.test_optim import CONFIGS, optimizer_max_diff

    A = {}
    m = lambda e, k: frag(frags, e, "metrics", k, "value")  # noqa: E731
    v = m("E1", "A1_max_fd_rel_err")
    A["A1"] = criterion("Per-op gradient vs central finite difference (float64)", "max relative error < 1e-7",
                        v, None if v is None else num(v) < 1e-7, "tests/test_gradcheck.py; E1 table")
    v = m("E1", "A2_max_torch_rel_err_f64")
    A["A2"] = criterion("Per-op output and gradient vs PyTorch (float64)", "max relative error < 1e-10",
                        v, None if v is None else num(v) < 1e-10, "tests/test_parity_ops.py; E1 table")
    v = m("E1", "A3_one_step_param_abs_f64")
    A["A3"] = criterion("One training step vs PyTorch, MLP and CNN (float64)", "max abs diff < 1e-12",
                        v, None if v is None else num(v) < 1e-12, "experiments/parity.py")
    v = m("E1", "A4_run_loss_abs_max_f64")
    A["A4"] = criterion(f"{frag(frags, 'E1', 'config', 'run_steps')}-step run vs PyTorch (float64)",
                        "loss diff < 1e-8 at every step", v, None if v is None else num(v) < 1e-8,
                        "experiments/parity.py")
    a5 = max(optimizer_max_diff(n, kw) for n, kw in CONFIGS)
    A["A5"] = criterion("SGD, momentum, Nesterov, Adam, AdamW vs torch.optim", "per-step param diff < 1e-12",
                        a5, a5 < 1e-12, "tests/test_optim.py")
    a6 = max(im2col_vs_naive(g) for g in GEOMETRIES)
    A["A6"] = criterion("conv2d im2col vs naive-loop reference (forward + backward)", "max abs diff < 1e-12",
                        a6, a6 < 1e-12, "tests/test_conv.py")
    v = m("E4", "bugs_located")
    n = frag(frags, "E4", "metrics", "bugs_located", "n")
    A["A7"] = criterion("Bug-injection demo", "checker names the injected op in 5 of 5 bugs",
                        None if v is None else f"{int(num(v))} of {n}", None if v is None else int(num(v)) == 5 == n,
                        "experiments/bughunt.py")
    e2 = frags.get("E2", {})
    headline = ["auc_absr_predicts_failure", "spearman_absr_vs_final_loss", "h1_heldout_accuracy",
                "h1_heldout_balanced_accuracy", "fraction_runs_train"]
    with_ci = all(e2.get("metrics", {}).get(k, {}).get("ci") for k in headline)
    evidence = provenance.prereg_evidence(ROOT)
    A["A8"] = criterion("E2 study pre-registered", "hypothesis, metric and threshold committed before first run; "
                        "CIs on every headline number",
                        {**evidence, "headline_numbers_with_ci": with_ci, "verdict": e2.get("verdict")},
                        None if common.QUICK or evidence["ordered"] is None else bool(evidence["ordered"] and with_ci),
                        "tests/test_provenance.py; git history")
    loc = sum(len(p.read_text().splitlines()) for p in (ROOT / "nano").glob("*.py"))
    A["A9"] = criterion("Library size", "under 1500 lines in nano/", loc, loc < 1500, "make loc")
    present = [e for e in EXPECTED if e in frags]
    repro = os.environ.get("NANO_REPRO") == "1"
    clean = os.environ.get("NANO_RAW_PREEXISTING") == "0"  # no cached sweep runs when make repro started
    value = {"fragments_present": present, "ran_under_make_repro": repro, "from_clean_clone": clean}
    ok = len(present) == len(EXPECTED)
    if repro and clean:  # this very run is the reproduction: judge it against the committed results
        cmp = {} if common.QUICK else {e: provenance.compare_with_committed(ROOT, e) for e in ("E2", "E3", "E4")}
        value["against_committed"] = cmp
        ok = ok and all(c is None or c["same_verdict"] for c in cmp.values())
        passed = ok
    else:  # otherwise cite the recorded reproductions, if any
        rec, ci_runs = _record("REPRO"), _record("CI_REPLICATIONS")
        if rec:
            value.update(clean_clone_commit=rec["clone_commit"][:7], clean_clone_identical=rec["deterministic_results_identical"])
        if ci_runs:
            value["ci_reruns_same_verdict"] = f"{ci_runs['same_verdict']} of {ci_runs['n_runs']}"
        verified = bool(rec.get("make_repro_succeeded") and rec.get("cache_created_after_clone"))
        passed = (True if verified else None) if ok else False
    A["A10"] = criterion("Reproduction", "make repro succeeds from a clean clone and regenerates results.json", value,
                         passed, "CI job .github/workflows/repro.yml; scripts/verify_repro.py")
    return A


def _record(name: str) -> dict:
    p = ROOT / "results" / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def check(results: dict) -> int:
    """Gate on the acceptance block that make repro recorded. Does not re-evaluate: context would be lost."""
    failed = [k for k, c in results["acceptance"].items() if c["pass"] is False]
    for k, c in results["acceptance"].items():
        print(f"{k:4s} { {True: 'PASS', None: 'n/a ', False: 'FAIL'}[c['pass']] }  {c['criterion']}")
    print(f"gate: {'FAILED ' + ', '.join(failed) if failed else 'ok'}")
    return 1 if failed else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="gate on the recorded report/results.json; evaluate nothing")
    if ap.parse_args().check:
        sys.exit(check(json.loads((ROOT / "report" / "results.json").read_text())))
    frags = {json.loads(p.read_text())["id"]: json.loads(p.read_text()) for p in (ROOT / "results").glob("*.json")}
    acc = acceptance(frags)
    evalkit.collect(ROOT / "results", ROOT / "report" / "results.json", acceptance=acc)
    for k, c in acc.items():
        print(f"{k:4s} {'PASS' if c['pass'] else ('n/a ' if c['pass'] is None else 'FAIL')}  {c['criterion']}: {c['value']}")


if __name__ == "__main__":
    main()
