from pathlib import Path

import pytest

from groundrl.category_wrong_accept_audit import run_category_wrong_accept_audit
from groundrl.dataset import load_dataset

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.mark.skipif(not (DATA / "chunks.jsonl").exists(), reason="no dataset")
def test_category_audit_deterministic_and_consistent():
    ds = load_dataset(DATA)
    tasks = ds.tasks["val"][:60]
    a = run_category_wrong_accept_audit(tasks, ds.index, 251, min_altered=1)
    assert a == run_category_wrong_accept_audit(tasks, ds.index, 251, min_altered=1)
    assert "unanswerable" not in a["by_type"]
    for e in a["by_type"].values():
        assert 0.0 <= e["v1_wrong_accept_rate"] <= 1.0
    assert 0.0 <= a["by_category"]["v1_wrong_accept_spread"] <= 1.0
