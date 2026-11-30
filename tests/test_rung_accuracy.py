from pathlib import Path

import pytest

from groundrl.dataset import load_dataset
from groundrl.rung_accuracy import average_ranks, run_rung_accuracy, spearman

DATA = Path(__file__).resolve().parents[1] / "data"


def test_average_ranks_ties():
    assert average_ranks([1, 1, 1, 0.8]) == [3.0, 3.0, 3.0, 1.0]


def test_spearman_basic():
    assert spearman([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)
    assert spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert spearman([1, 1, 1], [1, 2, 3]) is None


@pytest.mark.skipif(not (DATA / "chunks.jsonl").exists(), reason="no dataset")
def test_run_rung_accuracy_deterministic():
    ds = load_dataset(DATA)
    tasks = ds.tasks["val"][:30]
    a = run_rung_accuracy(tasks, ds.index, 7)
    assert a == run_rung_accuracy(tasks, ds.index, 7)
    assert a["rungs"]["exploit_acceptance"]["strict"] == 0.0
