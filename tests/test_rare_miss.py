from groundrl.rare_miss import run_rare_miss


def test_deterministic_and_keys():
    a = run_rare_miss([2, 8], 5000, 0.01, 0.05, 0.2, 0.8, 7)
    assert a == run_rare_miss([2, 8], 5000, 0.01, 0.05, 0.2, 0.8, 7)
    assert set(a["group_size"]) == {"2", "8"}


def test_no_rare_mode_means_always_miss():
    r = run_rare_miss([8], 5000, 0.0, 0.0, 0.5, 0.5, 3)
    assert r["group_size"]["8"]["rare_miss_probability"] == 1.0


def test_always_rare_mode_means_never_miss():
    r = run_rare_miss([4], 5000, 0.5, 0.5, 0.3, 0.3, 3)
    assert r["group_size"]["4"]["rare_miss_probability"] < 0.2
