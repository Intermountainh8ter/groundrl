from pathlib import Path

import pytest

from groundrl.dataset import load_dataset
from groundrl.family_by_rung import run_family_by_rung

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.mark.skipif(not (DATA / "chunks.jsonl").exists(), reason="no dataset")
def test_family_by_rung_deterministic_and_strict_zero():
    ds = load_dataset(DATA)
    tasks = ds.tasks["val"][:30]
    a = run_family_by_rung(tasks, ds.index, 7)
    assert a == run_family_by_rung(tasks, ds.index, 7)
    assert a["by_family"]["max_acceptance_on_strictest_rung"] == 0.0
