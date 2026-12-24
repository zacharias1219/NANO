"""Evidence taken from git history: was E2 really planned before it was run (A8), and does a
regenerated result agree with the committed one (A10)?"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

PLAN, CONFIG, RESULT = "docs/PREREGISTRATION_E2.md", "experiments/e2_config.json", "results/E2.json"


def _git(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)


def _commits(root: Path, path: str, *flags: str) -> list[str]:
    """Commits touching ``path``, oldest first."""
    return _git(root, "log", "--reverse", "--format=%H", *flags, "--", path).stdout.split()


def _strictly_before(root: Path, a: str, b: str) -> bool:
    return a != b and _git(root, "merge-base", "--is-ancestor", a, b).returncode == 0


def prereg_evidence(root: Path) -> dict:
    """Plan added -> config last touched -> first E2 result, each a strict ancestor of the next.

    ``ordered`` is None when history is unavailable (a shallow clone): unverifiable is not a pass.
    Touching the config after the first result also breaks the order, which is the point.
    """
    shallow = _git(root, "rev-parse", "--is-shallow-repository").stdout.strip() != "false"
    plan = _commits(root, PLAN, "--diff-filter=A")[:1]
    config = _commits(root, CONFIG)[-1:]
    result = _commits(root, RESULT, "--diff-filter=A")[:1]
    chain = [*plan, *config, *result]
    if shallow:
        ordered = None
    elif not plan or not config:
        ordered = False
    else:
        ordered = all(_strictly_before(root, a, b) for a, b in zip(chain, chain[1:]))
    short = lambda c: c[0][:7] if c else None
    return {"preregistration_commit": short(plan), "config_freeze_commit": short(config),
            "first_result_commit": short(result), "ordered": ordered}


def compare_with_committed(root: Path, exp_id: str) -> dict | None:
    """Compare results/<exp_id>.json on disk with the version committed at HEAD."""
    path = f"results/{exp_id}.json"
    shown = _git(root, "show", f"HEAD:{path}")
    if shown.returncode or not (root / path).exists():
        return None
    old, new = json.loads(shown.stdout), json.loads((root / path).read_text())
    a, b = old.get("metrics", {}), new.get("metrics", {})
    diffs = [abs(float(a[k]["value"]) - float(b[k]["value"])) for k in a.keys() & b.keys()
             if a[k].get("value") is not None and b[k].get("value") is not None]
    return {"same_verdict": old.get("verdict") == new.get("verdict"), "max_metric_diff": max(diffs, default=0.0)}
