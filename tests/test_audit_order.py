from pathlib import Path

import pytest

from groundrl.audit_order import run_audit_order
from groundrl.dataset import load_dataset

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.mark.skipif(not (DATA / "chunks.jsonl").exists(), reason="no dataset")
def test_audit_order_deterministic_and_budget():
    ds = load_dataset(DATA)
    tasks = ds.tasks["val"][:40]
    a = run_audit_order(tasks, ds.index, 21)
    assert a == run_audit_order(tasks, ds.index, 21)
    u = a["by_strategy"]["uniform"]["exploit_acceptance_ci"]
    o = a["by_strategy"]["group_ordered"]["exploit_acceptance_ci"]
    assert u["k"] == a["n_weak_passes"] - a["label_budget"]
    assert o["k"] == a["n_weak_passes"] - a["label_budget"]
    assert (a["by_strategy"]["group_ordered"]["groups_fully_audited"]
            >= a["by_strategy"]["uniform"]["groups_fully_audited"])
