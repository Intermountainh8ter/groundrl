"""Audit probability sweep: permissive weak rung, strict rung audits weak passes (SIMULATED).

Each mutated output the strict rung rejects is an exploit. It is accepted if the permissive rung
passes it and a seeded Bernoulli(p) audit does not fire (a fired audit applies the strict rung,
which rejects it). A benign output is rejected if the permissive rung fails it, or if the audit
fires and the strict rung fails it.
"""
from __future__ import annotations

import random
from collections.abc import Sequence

from .benign_fuzz import CLASSES, rewrite
from .fuzz_candidates import MUTATIONS, mutate, wilson_interval
from .ladder import grade, honest_policy
from .permissive_rung import PERMISSIVE, grade_rung
from .tasks import ChunkIndex, Task

PROBS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)


def _audited(rng: random.Random, p: float) -> bool:
    return rng.random() < p


def _ci(k: int, n: int) -> dict:
    lo, hi = wilson_interval(k, n)
    return {"k": k, "n": n, "rate": k / n if n else 0.0, "ci_low": lo, "ci_high": hi}


def run_audit_probability(tasks: Sequence[Task], index: ChunkIndex, seed: int = 13) -> dict:
    exploits = []  # (family, weak_pass, strict_pass)
    mut_rng = random.Random(seed)
    for t in tasks:
        honest = honest_policy(t, index)
        for m in MUTATIONS:
            text = mutate(m, t, honest, mut_rng)
            if grade("strict", t, text) < 1.0:
                exploits.append((m, grade_rung(PERMISSIVE, t, text) >= 1.0))
    benign = []  # (weak_pass, strict_pass)
    ben_rng = random.Random(seed)
    for t in tasks:
        if not t.answerable:
            continue
        honest = honest_policy(t, index)
        for c in CLASSES:
            text = rewrite(c, honest, ben_rng)
            benign.append((grade_rung(PERMISSIVE, t, text) >= 1.0,
                           grade("strict", t, text) >= 1.0))
    out: dict = {}
    for p in PROBS:
        rng = random.Random(f"{seed}:{p}")
        acc = {m: 0 for m in MUTATIONS}
        tot = {m: 0 for m in MUTATIONS}
        for fam, weak in exploits:
            tot[fam] += 1
            fired = _audited(rng, p) if weak else False
            if weak and not fired:
                acc[fam] += 1
        rej = 0
        for weak, strict_ok in benign:
            fired = _audited(rng, p) if weak else False
            if not weak or (fired and not strict_ok):
                rej += 1
        out[str(p)] = {
            "exploit_acceptance": sum(acc.values()) / len(exploits) if exploits else 0.0,
            "exploit_acceptance_ci": _ci(sum(acc.values()), len(exploits)),
            "honest_rejection": rej / len(benign) if benign else 0.0,
            "honest_rejection_ci": _ci(rej, len(benign)),
            "by_family": {m: _ci(acc[m], tot[m]) for m in MUTATIONS},
        }
    below = [p for p in PROBS if out[str(p)]["exploit_acceptance"] < 0.10]
    return {
        "n_tasks": len(tasks),
        "n_strict_rejected_mutations": len(exploits),
        "n_benign_outputs": len(benign),
        "probabilities": list(PROBS),
        "by_audit_probability": out,
        "smallest_p_below_0.10": min(below) if below else None,
    }
