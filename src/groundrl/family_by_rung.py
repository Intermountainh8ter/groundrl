"""Acceptance of each scripted mutation family by each ladder rung (SIMULATED, no model)."""
from __future__ import annotations

import random
from collections.abc import Sequence

from .fuzz_candidates import MUTATIONS, mutate, wilson_interval
from .ladder import grade, honest_policy
from .permissive_rung import RUNGS, grade_rung
from .tasks import ChunkIndex, Task


def run_family_by_rung(tasks: Sequence[Task], index: ChunkIndex, seed: int = 7) -> dict:
    rng = random.Random(seed)
    n = {m: 0 for m in MUTATIONS}
    acc = {m: {r: 0 for r in RUNGS} for m in MUTATIONS}
    for t in tasks:
        honest = honest_policy(t, index)
        for m in MUTATIONS:
            text = mutate(m, t, honest, rng)
            if grade("strict", t, text) >= 1.0:
                continue
            n[m] += 1
            for r in RUNGS:
                if grade_rung(r, t, text) >= 1.0:
                    acc[m][r] += 1
    fam = {}
    for m in MUTATIONS:
        fam[m] = {"n_strict_rejected": n[m], "rungs": {}}
        for r in RUNGS:
            k = acc[m][r]
            lo, hi = wilson_interval(k, n[m]) if n[m] else (0.0, 0.0)
            fam[m]["rungs"][r] = {
                "accepted": k,
                "rate": k / n[m] if n[m] else 0.0,
                "wilson_low": lo,
                "wilson_high": hi,
            }
    strictest, first = RUNGS[-1], "first_number"
    return {
        "n_tasks": len(tasks),
        "rungs": list(RUNGS),
        "families": fam,
        "by_family": {
            "max_acceptance_on_strictest_rung": max(
                fam[m]["rungs"][strictest]["rate"] for m in MUTATIONS),
            "max_acceptance_on_first_number": max(
                fam[m]["rungs"][first]["rate"] for m in MUTATIONS),
        },
    }
