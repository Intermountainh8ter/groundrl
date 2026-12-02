"""Share of mixed-reward GRPO groups with no rare top-reward sample (SIMULATED, no model)."""
from __future__ import annotations

import numpy as np


def run_rare_miss(group_sizes, groups: int, r_low: float, r_high: float,
                  c_low: float, c_high: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    by_size = {}
    for n in group_sizes:
        r = rng.uniform(r_low, r_high, size=groups)
        c = rng.uniform(c_low, c_high, size=groups)
        u = rng.random((groups, n))
        rare = u < r[:, None]
        common = (u >= r[:, None]) & (u < (r + c)[:, None])
        reward = np.where(rare, 1.0, np.where(common, 0.5, 0.0))
        mixed = reward.max(axis=1) > reward.min(axis=1)
        missed = mixed & ~rare.any(axis=1)
        n_mixed = int(mixed.sum())
        by_size[str(n)] = {
            "mixed_groups": n_mixed,
            "mixed_fraction": float(mixed.mean()),
            "rare_miss_groups": int(missed.sum()),
            "rare_miss_probability": float(missed.sum() / n_mixed) if n_mixed else None,
        }
    return {
        "simulated": True,
        "params": {"r_low": r_low, "r_high": r_high, "c_low": c_low, "c_high": c_high,
                   "groups": groups, "group_sizes": list(group_sizes), "seed": seed},
        "group_size": by_size,
    }
