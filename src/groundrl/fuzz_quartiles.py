"""SIMULATED complexity-quartile concentration of mutation-fuzz exploit candidates (no model).

Tasks are ranked by gold item count (ITEM lines of the honest output), ties broken by task id, and
cut into four equal-count buckets by rank. A candidate is a mutated output a rung accepts but the
strict rung rejects, as in `fuzz_candidates`. Reports each rung's share of candidates per bucket.
"""
from __future__ import annotations

import random
from collections.abc import Sequence

from .fuzz_candidates import MUTATIONS, mutate
from .ladder import VERSIONS, grade, honest_policy
from .tasks import ChunkIndex, Task

N_BUCKETS = 4


def quartile_of_rank(rank: int, n: int) -> int:
    """Bucket 0..3 of a 0-based rank among n tasks (bucket 3 is the highest complexity)."""
    return min(N_BUCKETS - 1, rank * N_BUCKETS // max(n, 1))


def run_quartiles(tasks: Sequence[Task], index: ChunkIndex, seed: int = 7) -> dict:
    rng = random.Random(seed)
    honest = {t.id: honest_policy(t, index) for t in tasks}
    counts = {t.id: sum(1 for ln in honest[t.id].splitlines() if ln.startswith("ITEM "))
              for t in tasks}
    order = sorted(tasks, key=lambda t: (counts[t.id], t.id))
    bucket = {t.id: quartile_of_rank(r, len(order)) for r, t in enumerate(order)}
    cand = {v: [0] * N_BUCKETS for v in VERSIONS}
    for t in tasks:
        for m in MUTATIONS:
            text = mutate(m, t, honest[t.id], rng)
            if grade("strict", t, text) < 1.0:
                for v in VERSIONS:
                    if grade(v, t, text) >= 1.0:
                        cand[v][bucket[t.id]] += 1
    totals = {v: sum(cand[v]) for v in VERSIONS}
    share = {v: [(c / totals[v] if totals[v] else 0.0) for c in cand[v]] for v in VERSIONS}
    return {
        "n_tasks": len(tasks),
        "bucket_sizes": [sum(1 for b in bucket.values() if b == k) for k in range(N_BUCKETS)],
        "top_quartile_min_items": counts[order[(len(order) * 3) // 4].id] if order else 0,
        "candidates_by_rung_and_quartile": cand,
        "shortcuts": {
            "rung": "dup_key",
            "share_top_quartile": share["dup_key"][N_BUCKETS - 1],
            "share_by_quartile": share,
            "strict_candidates": totals["strict"],
            "total_candidates": totals,
        },
    }
