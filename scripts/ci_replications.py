"""Record what every weekly `repro` run on GitHub measured for E2 -> results/CI_REPLICATIONS.json.

    python scripts/ci_replications.py      # needs an authenticated `gh`

Each run recomputes all 810 E2 runs from scratch on whatever CPU GitHub assigns, so together they
show how far the study's numbers move across machines. Values are parsed from the job logs.
"""
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "repos/zacharias1219/NANO/actions"
KEYS = ["auc_absr_predicts_failure", "spearman_absr_vs_final_loss", "fraction_runs_train", "h1_heldout_accuracy",
        "h1_heldout_balanced_accuracy", "exploratory_X1_auc_neg_log_first_grad",
        "exploratory_X2_auc_forward_attenuation"]


def gh(path: str) -> str:
    return subprocess.run(["gh", "api", f"{REPO}/{path}"], capture_output=True, text=True, check=True).stdout


def main():
    committed = json.loads((ROOT / "results/E2.json").read_text())
    runs = []
    listing = json.loads(gh("workflows/repro.yml/runs?per_page=100"))["workflow_runs"]
    for r in sorted(listing, key=lambda r: r["created_at"]):
        job = json.loads(gh(f"runs/{r['id']}/jobs"))["jobs"][0]
        log = gh(f"jobs/{job['id']}/logs")
        verdict = re.search(r"Z verdict: (.+)", log)
        if not verdict:
            continue
        found = {k: re.search(rf'"{k}": {{\s*\S+Z\s+"value": ([\d.eE+-]+)', log) for k in KEYS}
        numbers = {k: float(m.group(1)) if m else None for k, m in found.items()}
        runs.append({"run_id": r["id"], "date": r["created_at"][:10], "commit": r["head_sha"][:7],
                     "verdict": verdict.group(1).strip(), **numbers})
    vals = {k: [r[k] for r in runs if r[k] is not None] for k in KEYS}
    doc = {"id": "CI_REPLICATIONS", "n_runs": len(runs), "committed_verdict": committed["verdict"],
           "same_verdict": sum(r["verdict"] == committed["verdict"] for r in runs),
           "n_distinct_outcomes": len({tuple(r[k] for k in KEYS) for r in runs}),
           "ranges": {k: {"min": min(v), "max": max(v), "committed": committed["metrics"][k]["value"]}
                      for k, v in vals.items() if v}, "runs": runs}
    (ROOT / "results/CI_REPLICATIONS.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({k: v for k, v in doc.items() if k != "runs"}, indent=1))


if __name__ == "__main__":
    main()
