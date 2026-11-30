from pathlib import Path

import pytest

from groundrl.audit_probability import PROBS, run_audit_probability
from groundrl.dataset import load_dataset

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.mark.skipif(not (DATA / "chunks.jsonl").exists(), reason="no dataset")
def test_audit_probability_deterministic_and_endpoints():
    ds = load_dataset(DATA)
    tasks = ds.tasks["train"][:30]
    a = run_audit_probability(tasks, ds.index, 13)
    assert a == run_audit_probability(tasks, ds.index, 13)
    by = a["by_audit_probability"]
    assert set(by) == {str(p) for p in PROBS}
    assert by["1.0"]["exploit_acceptance"] == 0.0
    assert by["0.0"]["exploit_acceptance"] >= by["0.5"]["exploit_acceptance"]
    assert by["0.0"]["honest_rejection"] <= by["1.0"]["honest_rejection"] + 1e-9
