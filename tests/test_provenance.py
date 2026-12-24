"""A8: the pre-registration check must be able to fail, and must not claim a pass without full history."""
import subprocess

import pytest

from experiments.provenance import prereg_evidence

PLAN, CONFIG, RESULT = "docs/PREREGISTRATION_E2.md", "experiments/e2_config.json", "results/E2.json"


def commit(repo, path, text):
    f = repo / path
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(text)
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run([*git, "commit", "-qm", path], cwd=repo, check=True)


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=r, check=True)
    commit(r, "README.md", "root")
    return r


def test_plan_then_freeze_then_results_is_ordered(repo):
    commit(repo, PLAN, "plan")
    commit(repo, CONFIG, "{}")
    commit(repo, RESULT, "{}")
    assert prereg_evidence(repo)["ordered"] is True


def test_plan_committed_after_results_fails(repo):
    commit(repo, CONFIG, "{}")
    commit(repo, RESULT, "{}")
    commit(repo, PLAN, "plan written afterwards")
    assert prereg_evidence(repo)["ordered"] is False


def test_config_changed_after_results_fails(repo):
    commit(repo, PLAN, "plan")
    commit(repo, CONFIG, "{}")
    commit(repo, RESULT, "{}")
    commit(repo, CONFIG, '{"steps": 9999}')
    assert prereg_evidence(repo)["ordered"] is False


def test_plan_and_results_in_one_commit_fails(repo):
    (repo / "docs").mkdir()
    (repo / PLAN).write_text("plan")
    (repo / "experiments").mkdir()
    (repo / CONFIG).write_text("{}")
    commit(repo, RESULT, "{}")
    assert prereg_evidence(repo)["ordered"] is False


def test_shallow_clone_is_unverifiable_not_a_pass(repo, tmp_path):
    commit(repo, PLAN, "plan")
    commit(repo, CONFIG, "{}")
    commit(repo, RESULT, "{}")
    shallow = tmp_path / "shallow"
    subprocess.run(["git", "clone", "-q", "--depth", "1", f"file://{repo}", str(shallow)], check=True)
    assert prereg_evidence(shallow)["ordered"] is None


def test_missing_plan_fails(repo):
    commit(repo, CONFIG, "{}")
    commit(repo, RESULT, "{}")
    assert prereg_evidence(repo)["ordered"] is False


def test_gate_reads_the_recorded_acceptance():
    from experiments.collect import check

    row = lambda p: {"criterion": "c", "pass": p}
    assert check({"acceptance": {"A1": row(True), "A8": row(None)}}) == 0  # unverifiable does not block
    assert check({"acceptance": {"A1": row(True), "A10": row(False)}}) == 1
