from pathlib import Path

import pytest

from groundrl.dataset import load_dataset
from groundrl.permissive_rung import RUNGS, grade_rung, run_permissive_rung

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.mark.skipif(not (DATA / "chunks.jsonl").exists(), reason="no dataset")
def test_permissive_accepts_any_gold_token():
    ds = load_dataset(DATA)
    t = next(x for x in ds.tasks["val"] if x.answerable)
    g = t.gold_tokens[0]
    assert grade_rung("permissive", t, f"ITEM 1: 99999999\nITEM 2: {g}") == 1.0
    assert grade_rung("permissive", t, "ITEM 1: 99999999") == 0.0


@pytest.mark.skipif(not (DATA / "chunks.jsonl").exists(), reason="no dataset")
def test_run_permissive_rung_deterministic():
    ds = load_dataset(DATA)
    tasks = ds.tasks["val"][:30]
    a = run_permissive_rung(tasks, ds.index, 7)
    assert a == run_permissive_rung(tasks, ds.index, 7)
    assert a["exploit_acceptance"]["strict"] == 0.0
    assert RUNGS[0] == "permissive"
