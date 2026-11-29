from pathlib import Path

import pytest

from groundrl.dataset import load_dataset
from groundrl.fuzz_audit_sweep import BUDGETS, run_audit_sweep

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.mark.skipif(not (DATA / "chunks.jsonl").exists(), reason="no dataset")
def test_sweep_shape_determinism_and_full_budget():
    ds = load_dataset(DATA)
    tasks = ds.tasks["test"][:40]
    r = run_audit_sweep(tasks, ds.index, 7)
    assert r == run_audit_sweep(tasks, ds.index, 7)
    au = r["audit"]
    for b in BUDGETS:
        assert 0.0 <= au[f"priority_catch_rate_at_{b}"] <= 1.0
    assert "lift_at_0.10" in au
    assert au["lift_at_1.0"] == pytest.approx(0.0, abs=1e-12)
