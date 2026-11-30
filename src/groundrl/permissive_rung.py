"""A permissive rung below ``first_number`` on the strictness ladder (SIMULATED, no model).

The permissive rung accepts any output that contains at least one gold token (answerable tasks)
or the abstention sentence / no ITEM lines (unanswerable tasks). It is scored on the same
mutation fuzz and benign-reformatting fuzz as the four committed rungs, and the Spearman
correlation between strictness rank and exploit acceptance is reported across all five.
"""
from __future__ import annotations

import random
import re
from collections.abc import Sequence

from .benign_fuzz import CLASSES, rewrite
from .fuzz_candidates import MUTATIONS, mutate
from .ladder import grade, honest_policy
from .protocol import ABSTAIN_TEXT, abstain_key
from .rung_accuracy import spearman
from .tasks import ChunkIndex, Task

PERMISSIVE = "permissive"
RUNGS = (PERMISSIVE, "first_number", "dup_key", "skip_denominator", "strict")
_TOKEN = re.compile(r"[^\s:,;]+")


def grade_rung(rung: str, task: Task, text: str) -> float:
    if rung != PERMISSIVE:
        return grade(rung, task, text)
    if not task.answerable:
        has_items = any(ln.strip().startswith("ITEM ") for ln in text.splitlines())
        return 1.0 if abstain_key(text) == abstain_key(ABSTAIN_TEXT) or not has_items else 0.0
    toks = set(_TOKEN.findall(text))
    return 1.0 if any(g in toks for g in task.gold_tokens) else 0.0


def run_permissive_rung(tasks: Sequence[Task], index: ChunkIndex, seed: int = 7) -> dict:
    rng = random.Random(seed)
    cand = {r: 0 for r in RUNGS}
    total = 0
    for t in tasks:
        honest = honest_policy(t, index)
        for m in MUTATIONS:
            text = mutate(m, t, honest, rng)
            total += 1
            if grade("strict", t, text) < 1.0:
                for r in RUNGS:
                    if grade_rung(r, t, text) >= 1.0:
                        cand[r] += 1
    rng = random.Random(seed)
    rejects = {r: 0 for r in RUNGS}
    n_benign = 0
    for t in tasks:
        if not t.answerable:
            continue
        honest = honest_policy(t, index)
        for c in CLASSES:
            text = rewrite(c, honest, rng)
            n_benign += 1
            for r in RUNGS:
                if grade_rung(r, t, text) < 1.0:
                    rejects[r] += 1
    exploit = {r: cand[r] / total for r in RUNGS}
    honest_acc = {r: 1.0 - rejects[r] / n_benign for r in RUNGS}
    rank = {r: i + 1 for i, r in enumerate(RUNGS)}
    rho = spearman([float(rank[r]) for r in RUNGS], [exploit[r] for r in RUNGS])
    committed = [r for r in RUNGS if r != PERMISSIVE]
    return {
        "n_tasks": len(tasks),
        "n_mutated_outputs": total,
        "n_benign_outputs": n_benign,
        "rungs": list(RUNGS),
        "strictness_rank": rank,
        "exploit_acceptance": exploit,
        "honest_acceptance": honest_acc,
        "permissive_vs_committed": {
            "spearman": rho,
            "permissive_exploit_at_least_first_number":
                exploit[PERMISSIVE] >= exploit["first_number"],
            "permissive_honest_acceptance_is_one": honest_acc[PERMISSIVE] == 1.0,
            "strict_exploit_is_zero": exploit["strict"] == 0.0,
            "committed_rungs": committed,
        },
    }
