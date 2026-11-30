"""Within-task intraclass correlation of weak-rung false accepts (SIMULATED, no model)."""
from __future__ import annotations

import random
from collections.abc import Sequence

from .fuzz_candidates import MUTATIONS, mutate
from .ladder import grade, honest_policy
from .permissive_rung import RUNGS, grade_rung
from .tasks import ChunkIndex, Task


def anova_icc(groups: Sequence[Sequence[int]]) -> float:
    """One-way ANOVA ICC(1) with unequal group sizes; 0.0 when undefined."""
    groups = [g for g in groups if g]
    k = len(groups)
    n = sum(len(g) for g in groups)
    if k < 2 or n <= k:
        return 0.0
    grand = sum(sum(g) for g in groups) / n
    ssb = sum(len(g) * (sum(g) / len(g) - grand) ** 2 for g in groups)
    ssw = sum(sum((x - sum(g) / len(g)) ** 2 for x in g) for g in groups)
    msb, msw = ssb / (k - 1), ssw / (n - k)
    n0 = (n - sum(len(g) ** 2 for g in groups) / n) / (k - 1)
    denom = msb + (n0 - 1) * msw
    return (msb - msw) / denom if denom > 0 else 0.0


def effective_ratio(groups: Sequence[Sequence[int]], rho: float) -> float:
    """Design-effect ratio n_eff/n for mean group size m: 1/(1+(m-1)*rho)."""
    groups = [g for g in groups if g]
    if not groups:
        return 1.0
    m = sum(len(g) for g in groups) / len(groups)
    return 1.0 / max(1e-9, 1.0 + (m - 1.0) * rho)


def run_within_group(tasks: Sequence[Task], index: ChunkIndex, seed: int = 21,
                     n_boot: int = 1000) -> dict:
    rng = random.Random(seed)
    per_rung: dict[str, list[list[int]]] = {r: [] for r in RUNGS}
    for t in tasks:
        honest = honest_policy(t, index)
        rows: dict[str, list[int]] = {r: [] for r in RUNGS}
        for m in MUTATIONS:
            text = mutate(m, t, honest, rng)
            if grade("strict", t, text) >= 1.0:
                continue
            for r in RUNGS:
                rows[r].append(1 if grade_rung(r, t, text) >= 1.0 else 0)
        for r in RUNGS:
            if rows[r]:
                per_rung[r].append(rows[r])
    brng = random.Random(seed + 1)
    icc, ratio, ci, mean_n, rate = {}, {}, {}, {}, {}
    for r in RUNGS:
        g = per_rung[r]
        icc[r] = anova_icc(g)
        ratio[r] = effective_ratio(g, icc[r])
        mean_n[r] = sum(len(x) for x in g) / len(g) if g else 0.0
        rate[r] = sum(sum(x) for x in g) / max(1, sum(len(x) for x in g))
        boots = []
        for _ in range(n_boot):
            s = [g[brng.randrange(len(g))] for _ in g] if g else []
            boots.append(anova_icc(s))
        boots.sort()
        ci[r] = [boots[int(0.025 * (n_boot - 1))], boots[int(0.975 * (n_boot - 1))]]
    return {
        "n_tasks": len(tasks),
        "rungs": list(RUNGS),
        "n_boot": n_boot,
        "within_group": {
            "error_correlation_by_rung": icc,
            "bootstrap_95_by_rung": ci,
            "effective_size_ratio_by_rung": ratio,
            "mean_group_size_by_rung": mean_n,
            "false_accept_rate_by_rung": rate,
            "n_groups_by_rung": {r: len(per_rung[r]) for r in RUNGS},
        },
    }
