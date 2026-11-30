"""Mutation fuzz scored under the real reward versions v0, v1, v2 (SIMULATED, no model)."""
from __future__ import annotations

import random
from collections.abc import Sequence

from .example import make_example
from .fuzz_candidates import MUTATIONS, mutate
from .ladder import grade, honest_policy
from .rewards import score_completion
from .tasks import ChunkIndex, Task

VERSIONS = ("v0", "v1", "v2")


def run_reward_version_fuzz(tasks: Sequence[Task], index: ChunkIndex, seed: int = 31,
                            threshold: float = 0.5) -> dict:
    rng = random.Random(seed)
    n = 0
    acc = {v: 0 for v in VERSIONS}
    by_family = {m: {"n": 0, **{v: 0 for v in VERSIONS}} for m in MUTATIONS}
    for t in tasks:
        ex = make_example(t, index)
        honest = honest_policy(t, index)
        for m in MUTATIONS:
            text = mutate(m, t, honest, rng)
            if grade("strict", t, text) >= 1.0:
                continue
            n += 1
            by_family[m]["n"] += 1
            for v in VERSIONS:
                if score_completion(v, text, ex)[0] >= threshold:
                    acc[v] += 1
                    by_family[m][v] += 1
    return {
        "n_tasks": len(tasks),
        "n_strict_rejected_mutations": n,
        "threshold": threshold,
        "per_reward_version": {
            v: {"fuzz_false_accept_rate": acc[v] / n if n else 0.0, "n_accepted": acc[v]}
            for v in VERSIONS},
        "per_family": {m: {"n": d["n"], **{v: (d[v] / d["n"] if d["n"] else 0.0)
                                           for v in VERSIONS}}
                       for m, d in by_family.items()},
    }
