"""Share of all-equal binary-reward GRPO groups when per-prompt success varies (SIMULATED)."""
from __future__ import annotations

import numpy as np


def run_beta_degenerate(group_sizes, groups: int, alpha: float, beta: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    frac, homog, analytic = {}, {}, {}
    for n in group_sizes:
        p = rng.beta(alpha, beta, size=groups)
        k = (rng.random((groups, n)) < p[:, None]).sum(axis=1)
        frac[str(n)] = float(np.mean((k == 0) | (k == n)))
        homog[str(n)] = 2 * 0.5 ** n
        if alpha == 1 and beta == 1:
            analytic[str(n)] = 2 / (n + 1)
    out = {
        "simulated": True,
        "params": {"alpha": alpha, "beta": beta, "groups": groups,
                   "group_sizes": list(group_sizes), "seed": seed},
        "degenerate_groups": {"by_group_size": frac, "homogeneous_p_0.5": homog,
                              "analytic_beta_1_1": analytic},
    }
    if "8" in frac:
        out["degenerate_groups"]["fraction_at_group_size_8"] = frac["8"]
        out["degenerate_groups"]["ratio_to_homogeneous_at_group_size_8"] = frac["8"] / homog["8"]
    return out
