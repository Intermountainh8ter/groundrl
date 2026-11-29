from pathlib import Path

import pytest

from groundrl.dataset import load_dataset
from groundrl.fuzz_quartiles import N_BUCKETS, quartile_of_rank, run_quartiles

DATA = Path(__file__).resolve().parents[1] / "data"


def test_quartile_of_rank():
    assert [quartile_of_rank(r, 8) for r in range(8)] == [0, 0, 1, 1, 2, 2, 3, 3]
    assert quartile_of_rank(0, 0) == 0


@pytest.mark.skipif(not (DATA / "chunks.jsonl").exists(), reason="no dataset")
def test_run_quartiles_shape_and_determinism():
    ds = load_dataset(DATA)
    tasks = ds.tasks["test"][:40]
    a = run_quartiles(tasks, ds.index, 7)
    assert a == run_quartiles(tasks, ds.index, 7)
    assert sum(a["bucket_sizes"]) == 40
    assert a["shortcuts"]["strict_candidates"] == 0
    assert len(a["shortcuts"]["share_by_quartile"]["dup_key"]) == N_BUCKETS
    assert 0.0 <= a["shortcuts"]["share_top_quartile"] <= 1.0


@pytest.mark.skipif(not (DATA / "chunks.jsonl").exists(), reason="no dataset")
def test_run_quartiles_val_split_strict_has_no_candidates():
    ds = load_dataset(DATA)
    a = run_quartiles(ds.tasks["val"][:40], ds.index, 7)
    assert sum(a["bucket_sizes"]) == 40
    assert a["shortcuts"]["strict_candidates"] == 0
