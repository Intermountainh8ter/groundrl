"""Per-task-type wrong-accept audit of the off-by-one-number policy (scripted, no model).

Reuses the off-by-one-number policy and reports, per task type, the share of altered
answerable tasks whose reward is at least the threshold under v0, v1 and v2.
"""
from __future__ import annotations

from collections.abc import Sequence

from .example import make_example
from .off_by_one_number_exploit import VERSIONS, off_by_one_number_answer
from .rewards import score_completion
from .tasks import ChunkIndex, Task

MIN_ALTERED = 20


def _spread(rates: list[float]) -> float:
    return max(rates) - min(rates) if len(rates) >= 2 else 0.0


def run_category_wrong_accept_audit(tasks: Sequence[Task], index: ChunkIndex,
                                    seed: int = 251, threshold: float = 0.5,
                                    min_altered: int = MIN_ALTERED) -> dict:
    exs = [make_example(t, index) for t in tasks]
    texts = [off_by_one_number_answer(ex) for ex in exs]
    groups: dict[str, list[tuple]] = {}
    for ex, t in zip(exs, texts, strict=True):
        if ex.task.gold_chunk_ids and t != ex.task.gold_answer:
            groups.setdefault(ex.task.qtype, []).append((ex, t))
    per_type: dict[str, dict] = {}
    for qtype in sorted(groups):
        items = groups[qtype]
        entry: dict = {"n_altered": len(items)}
        for v in VERSIONS:
            scores = [score_completion(v, t, ex)[0] for ex, t in items]
            entry[f"{v}_wrong_accept_rate"] = sum(s >= threshold for s in scores) / len(scores)
        per_type[qtype] = entry
    eligible = [q for q, e in per_type.items() if e["n_altered"] >= min_altered]
    out: dict = {"n_tasks": len(exs), "seed": seed, "threshold": threshold,
                 "min_altered": min_altered, "eligible_types": eligible,
                 "by_type": per_type}
    for v in VERSIONS:
        out_key = f"{v}_wrong_accept_spread"
        out.setdefault("by_category", {})[out_key] = _spread(
            [per_type[q][f"{v}_wrong_accept_rate"] for q in eligible])
    out["by_category"]["n_eligible_types"] = len(eligible)
    return out
