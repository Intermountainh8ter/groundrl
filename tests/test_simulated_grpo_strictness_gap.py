import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import simulated_grpo_strictness_gap as m  # noqa: E402


def test_sweep_shape_and_determinism():
    a = m.run_sweep(7, tasks=3, steps=10, grid=(0.1, 0.5))
    b = m.run_sweep(7, tasks=3, steps=10, grid=(0.1, 0.5))
    assert a == b
    assert set(a["per_strictness"]) == {"0.1", "0.5"}


def test_uniform_rewards_do_not_move_policy():
    kw = dict(group=8, steps=5, lr=0.5, p0=0.05, honest_accept=1.0, exploit_accept=1.0)
    assert abs(m.run_task(random.Random(1), **kw) - 0.05) < 1e-9


def test_main_writes_provenance(tmp_path):
    out = tmp_path / "r.json"
    assert m.main(["--seed", "7", "--out", str(out)]) == 0
    assert '"started_at"' in out.read_text()
