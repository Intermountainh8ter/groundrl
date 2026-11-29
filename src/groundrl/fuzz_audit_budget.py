"""SIMULATED fixed-budget audit of weak-verifier passes in the mutation fuzz (no model).

The dup_key rung is the weak verifier and strict the auditor. Every dup_key-accepted output (the
honest output and each mutation) is a pass; a pass strict rejects is an exploit pass. A fixed
fraction of passes is audited either uniformly at random or by descending gold item count (ties
broken by a seeded shuffle); the catch rate is the share of exploit passes inside the audit.
"""
from __future__ import annotations

import math
import random
from collections.abc import Sequence

from .fuzz_candidates import MUTATIONS, mutate
from .ladder import grade, honest_policy
from .tasks import ChunkIndex, Task

N_UNIFORM = 200


def _catch(flags: Sequence[bool], picked: Sequence[int]) -> float:
    total = sum(flags)
    return sum(1 for i in picked if flags[i]) / total if total else 0.0


def run_audit_budget(tasks: Sequence[Task], index: ChunkIndex, seed: int = 7,
                     budget: float = 0.25) -> dict:
    rng = random.Random(seed)
    honest = {t.id: honest_policy(t, index) for t in tasks}
    items = {t.id: sum(1 for ln in honest[t.id].splitlines() if ln.startswith("ITEM "))
             for t in tasks}
    outputs: list[tuple[Task, str]] = []
    for t in tasks:
        outputs.append((t, honest[t.id]))
        for m in MUTATIONS:
            outputs.append((t, mutate(m, t, honest[t.id], rng)))
    passes = [(t, text) for t, text in outputs if grade("dup_key", t, text) >= 1.0]
    flags = [grade("strict", t, text) < 1.0 for t, text in passes]
    n = len(passes)
    k = math.ceil(budget * n)
    tiebreak = list(range(n))
    rng.shuffle(tiebreak)
    ranked = sorted(range(n), key=lambda i: (-items[passes[i][0].id], tiebreak[i]))
    priority = _catch(flags, ranked[:k])
    urng = random.Random(seed + 1)
    uniform = [_catch(flags, urng.sample(range(n), k)) for _ in range(N_UNIFORM)]
    return {
        "n_tasks": len(tasks),
        "audit": {
            "weak_rung": "dup_key",
            "auditor_rung": "strict",
            "budget": budget,
            "n_passes": n,
            "n_audited": k,
            "n_exploit_passes": sum(flags),
            f"priority_catch_rate_at_{budget}": priority,
            f"uniform_catch_rate_mean_at_{budget}": sum(uniform) / len(uniform),
            "n_uniform_audits": len(uniform),
        },
    }
