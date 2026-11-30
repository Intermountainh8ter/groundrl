"""Honest acceptance versus exploit acceptance per ladder rung (SIMULATED, no model).

Pairs the benign-reformatting fuzz (honest acceptance = 1 - false-reject rate) with the mutation
fuzz (exploit-candidate rate) for each rung and reports the tie-averaged Spearman correlation.
"""
from __future__ import annotations

from collections.abc import Sequence

from .benign_fuzz import run_benign_fuzz
from .fuzz_candidates import run_fuzz
from .ladder import VERSIONS
from .tasks import ChunkIndex, Task


def average_ranks(xs: Sequence[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    rx, ry = average_ranks(xs), average_ranks(ys)
    n = len(rx)
    mx, my = sum(rx) / n, sum(ry) / n
    sxx = sum((a - mx) ** 2 for a in rx)
    syy = sum((b - my) ** 2 for b in ry)
    if sxx == 0 or syy == 0:
        return None
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    return sxy / (sxx * syy) ** 0.5


def run_rung_accuracy(tasks: Sequence[Task], index: ChunkIndex, seed: int = 7) -> dict:
    benign = run_benign_fuzz(tasks, index, seed)["false_reject"]["rate_by_version"]
    exploit = run_fuzz(tasks, index, seed)["exploit_candidate_rate"]["by_rung"]
    honest = {v: 1.0 - benign[v] for v in VERSIONS}
    exp = {v: exploit[v] for v in VERSIONS}
    others = [v for v in VERSIONS if v != "strict"]
    return {
        "n_tasks": len(tasks),
        "rungs": {
            "versions": list(VERSIONS),
            "honest_acceptance": honest,
            "exploit_acceptance": exp,
            "rank_correlation_accuracy_vs_exploit": spearman(
                [honest[v] for v in VERSIONS], [exp[v] for v in VERSIONS]),
            "strict_honest_below_all_others": all(honest["strict"] < honest[v] for v in others),
            "strict_exploit_is_zero": exp["strict"] == 0.0,
        },
    }
