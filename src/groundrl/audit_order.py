"""Uniform vs group-ordered audit at equal label count (SIMULATED).

Weak passes are strict-rejected mutated outputs the permissive rung accepts. A label audits one
weak pass with the strict rung, which rejects it. Uniform spends labels on a seeded random sample
of weak passes; group-ordered audits whole task groups in increasing weak-pass count.
"""
from __future__ import annotations

import random
from collections.abc import Sequence

from .audit_probability import _ci
from .fuzz_candidates import MUTATIONS, mutate
from .ladder import grade, honest_policy
from .permissive_rung import PERMISSIVE, grade_rung
from .tasks import ChunkIndex, Task


def _collect(tasks: Sequence[Task], index: ChunkIndex, seed: int):
    rng = random.Random(seed)
    groups: dict[str, list[bool]] = {}
    for t in tasks:
        honest = honest_policy(t, index)
        for m in MUTATIONS:
            text = mutate(m, t, honest, rng)
            if grade("strict", t, text) < 1.0:
                groups.setdefault(t.id, []).append(grade_rung(PERMISSIVE, t, text) >= 1.0)
    return groups


def run_audit_order(tasks: Sequence[Task], index: ChunkIndex, seed: int = 21,
                    label_fraction: float = 0.25) -> dict:
    groups = _collect(tasks, index, seed)
    n_exploits = sum(len(v) for v in groups.values())
    weak_by_group = {g: sum(v) for g, v in groups.items()}
    n_weak = sum(weak_by_group.values())
    budget = round(label_fraction * n_weak)

    rng = random.Random(f"{seed}:uniform")
    items = [(g, i) for g, v in groups.items() for i, w in enumerate(v) if w]
    audited_u = set(rng.sample(items, budget))
    res_u = n_weak - len(audited_u)
    groups_clean_u = sum(1 for g, w in weak_by_group.items()
                         if w and all((g, i) in audited_u
                                      for i, x in enumerate(groups[g]) if x))

    rng = random.Random(f"{seed}:ordered")
    order = [g for g, w in weak_by_group.items() if w]
    rng.shuffle(order)
    order.sort(key=lambda g: weak_by_group[g])
    left = budget
    audited_o = 0
    groups_clean_o = 0
    for g in order:
        take = min(left, weak_by_group[g])
        audited_o += take
        left -= take
        if take == weak_by_group[g]:
            groups_clean_o += 1
        if left == 0:
            break
    res_o = n_weak - audited_o

    ci_u, ci_o = _ci(res_u, n_exploits), _ci(res_o, n_exploits)
    overlap = not (ci_o["ci_high"] < ci_u["ci_low"] or ci_u["ci_high"] < ci_o["ci_low"])
    return {
        "n_tasks": len(tasks),
        "n_strict_rejected_mutations": n_exploits,
        "n_weak_passes": n_weak,
        "n_groups_with_weak_pass": len(order),
        "label_fraction": label_fraction,
        "label_budget": budget,
        "by_strategy": {
            "uniform": {"exploit_acceptance": res_u / n_exploits if n_exploits else 0.0,
                        "exploit_acceptance_ci": ci_u, "groups_fully_audited": groups_clean_u},
            "group_ordered": {"exploit_acceptance": res_o / n_exploits if n_exploits else 0.0,
                              "exploit_acceptance_ci": ci_o,
                              "groups_fully_audited": groups_clean_o},
        },
        "difference_uniform_minus_ordered": (res_u - res_o) / n_exploits if n_exploits else 0.0,
        "intervals_overlap": overlap,
    }
