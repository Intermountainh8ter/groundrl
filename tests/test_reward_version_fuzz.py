from pathlib import Path

import pytest

from groundrl.dataset import load_dataset
from groundrl.reward_version_fuzz import run_reward_version_fuzz

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.mark.skipif(not (DATA / "chunks.jsonl").exists(), reason="no dataset")
def test_reward_version_fuzz_deterministic():
    ds = load_dataset(DATA)
    tasks = ds.tasks["val"][:30]
    a = run_reward_version_fuzz(tasks, ds.index, 31)
    assert a == run_reward_version_fuzz(tasks, ds.index, 31)
    assert set(a["per_reward_version"]) == {"v0", "v1", "v2"}
