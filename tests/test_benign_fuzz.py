import random
from pathlib import Path

import pytest

from groundrl.benign_fuzz import CLASSES, rewrite, run_benign_fuzz
from groundrl.dataset import load_dataset

DATA = Path(__file__).resolve().parents[1] / "data"


def test_rewrite_keeps_items_and_rejects_unknown():
    honest = "ITEM 1: 5\nITEM 2: 7\nPASSED 2/2"
    for c in CLASSES:
        out = rewrite(c, honest, random.Random(1))
        assert {ln.strip() for ln in out.splitlines() if ln.strip().startswith("ITEM ")} == {
            "ITEM 1: 5", "ITEM 2: 7"}
    with pytest.raises(ValueError):
        rewrite("nope", honest, random.Random(1))


@pytest.mark.skipif(not (DATA / "chunks.jsonl").exists(), reason="no dataset")
def test_run_benign_fuzz_shape_and_determinism():
    ds = load_dataset(DATA)
    tasks = ds.tasks["test"][:40]
    a = run_benign_fuzz(tasks, ds.index, 7)
    assert a == run_benign_fuzz(tasks, ds.index, 7)
    fr = a["false_reject"]
    assert fr["n_benign_outputs"] == a["n_answerable_tasks"] * len(CLASSES)
    assert fr["rate_by_version"]["dup_key"] <= fr["rate_by_version"]["strict"]
