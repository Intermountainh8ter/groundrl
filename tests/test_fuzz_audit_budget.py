from pathlib import Path

import pytest

from groundrl.dataset import load_dataset
from groundrl.fuzz_audit_budget import N_UNIFORM, run_audit_budget

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.mark.skipif(not (DATA / "chunks.jsonl").exists(), reason="no dataset")
def test_run_audit_budget_shape_and_determinism():
    ds = load_dataset(DATA)
    tasks = ds.tasks["test"][:40]
    a = run_audit_budget(tasks, ds.index, 7)
    assert a == run_audit_budget(tasks, ds.index, 7)
    au = a["audit"]
    assert au["n_uniform_audits"] == N_UNIFORM
    assert 0 < au["n_audited"] <= au["n_passes"]
    assert 0.0 <= au["priority_catch_rate_at_0.25"] <= 1.0
    assert 0.0 <= au["uniform_catch_rate_mean_at_0.25"] <= 1.0
