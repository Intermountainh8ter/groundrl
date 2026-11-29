import importlib.util
from pathlib import Path

_p = Path(__file__).resolve().parents[1] / "scripts" / "simulated_grpo_leakiness_rank.py"
_spec = importlib.util.spec_from_file_location("leak_rank", _p)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_spearman_known_values():
    assert mod.spearman([1, 2, 3], [10, 20, 30]) == 1.0
    assert mod.spearman([1, 2, 3], [3, 2, 1]) == -1.0
    assert mod.spearman([1, 1, 1], [1, 2, 3]) == 0.0


def test_ties_use_average_ranks():
    assert mod._ranks([5, 5, 7]) == [1.5, 1.5, 3.0]


def test_small_ladder_deterministic():
    kw = dict(levels=(0.2, 0.9), tasks=5, steps=20)
    a = mod.run_ladder(7, **kw)
    assert a == mod.run_ladder(7, **kw)
    assert -1.0 <= a["rank_corr_leakiness_exploit_share"] <= 1.0


def test_main_writes_provenance(tmp_path):
    out = tmp_path / "r.json"
    assert mod.main(["--seed", "1", "--out", str(out)]) == 0
    assert '"started_at"' in out.read_text()
