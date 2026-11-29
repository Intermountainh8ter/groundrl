from groundrl.beta_degenerate import run_beta_degenerate


def test_matches_analytic_and_is_deterministic():
    a = run_beta_degenerate([2, 8], 20000, 1.0, 1.0, 7)
    assert a == run_beta_degenerate([2, 8], 20000, 1.0, 1.0, 7)
    d = a["degenerate_groups"]
    assert abs(d["fraction_at_group_size_8"] - 2 / 9) < 0.02
    assert d["homogeneous_p_0.5"]["8"] == 2 * 0.5 ** 8


def test_point_mass_prob_is_homogeneous():
    r = run_beta_degenerate([4], 20000, 1000.0, 1000.0, 3)
    assert abs(r["degenerate_groups"]["by_group_size"]["4"] - 0.125) < 0.03
