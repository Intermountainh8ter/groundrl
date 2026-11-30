from pathlib import Path

import pytest

from groundrl.dataset import load_dataset
from groundrl.within_group_corr import anova_icc, effective_ratio, run_within_group

DATA = Path(__file__).resolve().parents[1] / "data"


def test_icc_extremes():
    assert anova_icc([[1, 1, 1], [0, 0, 0], [1, 1, 1], [0, 0, 0]]) == pytest.approx(1.0)
    assert anova_icc([[1, 0], [1, 0], [1, 0], [1, 0]]) < 0
    assert anova_icc([[1]]) == 0.0
    assert effective_ratio([[1, 0, 1, 0]], 0.0) == 1.0


@pytest.mark.skipif(not (DATA / "chunks.jsonl").exists(), reason="no dataset")
def test_within_group_deterministic():
    ds = load_dataset(DATA)
    tasks = ds.tasks["val"][:30]
    a = run_within_group(tasks, ds.index, 21, n_boot=50)
    assert a == run_within_group(tasks, ds.index, 21, n_boot=50)
    assert "permissive" in a["within_group"]["error_correlation_by_rung"]
