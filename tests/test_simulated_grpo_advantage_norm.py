import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import simulated_grpo_advantage_norm as m  # noqa: E402


def test_arm_shape_and_determinism():
    a = m.run_arm(7, tasks=5, steps=20)
    b = m.run_arm(7, tasks=5, steps=20)
    assert a == b
    assert set(a["final_exploit_prob"]) == {"std_norm", "mean_only"}
    assert isinstance(a["gap_at_least_min"], bool)


def test_uniform_rewards_do_not_move_either_arm():
    kw = dict(group=8, steps=5, lr=0.5, p0=0.05, honest_accept=1.0, exploit_accept=1.0)
    for arm in m.ARMS:
        assert abs(m.run_task(random.Random(1), arm, **kw) - 0.05) < 1e-9


def test_main_writes_provenance(tmp_path):
    out = tmp_path / "r.json"
    assert m.main(["--seed", "7", "--out", str(out)]) == 0
    assert '"started_at"' in out.read_text()
