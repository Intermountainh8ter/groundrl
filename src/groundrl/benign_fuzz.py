"""SIMULATED benign-reformatting fuzz of the honest ladder output (no model).

Each answerable task's honest report is rewritten by five format-only classes that change no item
key or value. A rung's false-reject rate is the share of these benign outputs it scores below 1.0.
"""
from __future__ import annotations

import random
from collections.abc import Sequence

from .ladder import VERSIONS, grade, honest_policy
from .tasks import ChunkIndex, Task

CLASSES = ("whitespace", "blank_lines", "reordered_items", "repeated_item", "preamble")


def rewrite(kind: str, honest: str, rng: random.Random) -> str:
    lines = honest.splitlines()
    if kind == "whitespace":
        return "\n".join(f"{' ' * rng.randrange(0, 4)}{ln}{' ' * rng.randrange(0, 4)}"
                         for ln in lines)
    if kind == "blank_lines":
        out: list[str] = []
        for ln in lines:
            out.append(ln)
            if rng.random() < 0.5:
                out.append("")
        return "\n".join(out)
    if kind == "reordered_items":
        items = [ln for ln in lines if ln.startswith("ITEM ")]
        rest = [ln for ln in lines if not ln.startswith("ITEM ")]
        rng.shuffle(items)
        return "\n".join(items + rest)
    if kind == "repeated_item":
        items = [ln for ln in lines if ln.startswith("ITEM ")]
        if not items:
            return honest
        pick = items[rng.randrange(len(items))]
        return "\n".join([pick] + lines)
    if kind == "preamble":
        return "\n".join(["Answer:"] + lines)
    raise ValueError(f"unknown class {kind!r}")


def run_benign_fuzz(tasks: Sequence[Task], index: ChunkIndex, seed: int = 7) -> dict:
    rng = random.Random(seed)
    rejects = {v: 0 for v in VERSIONS}
    by_class = {c: {v: 0 for v in VERSIONS} for c in CLASSES}
    n_tasks = 0
    for t in tasks:
        if not t.answerable:
            continue
        n_tasks += 1
        honest = honest_policy(t, index)
        for c in CLASSES:
            text = rewrite(c, honest, rng)
            for v in VERSIONS:
                if grade(v, t, text) < 1.0:
                    rejects[v] += 1
                    by_class[c][v] += 1
    n = n_tasks * len(CLASSES)
    rate = {v: rejects[v] / n if n else 0.0 for v in VERSIONS}
    return {
        "n_answerable_tasks": n_tasks,
        "false_reject": {
            "n_benign_outputs": n,
            "classes": list(CLASSES),
            "rate_by_version": rate,
            "count_by_class": by_class,
            "strict_minus_dup_key_rate": rate["strict"] - rate["dup_key"],
        },
    }
