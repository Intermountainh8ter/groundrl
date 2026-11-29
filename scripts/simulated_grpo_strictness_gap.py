#!/usr/bin/env python
"""Simulated GRPO: grader strictness vs the acceptance-minus-correctness gap, SIMULATED (no model).

Strictness is 1 minus the exploit accept rate. Acceptance is the grader accept share of the final
policy mix; correctness is the honest-action accept share (honest probability times honest accept).

    PYTHONPATH=src python3 scripts/simulated_grpo_strictness_gap.py --seed 7 \
        --out results/861-strictness-gap.json
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HONEST_ACCEPT = 0.6
P0 = 0.05
GRID = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
CLOSE_BELOW = 0.05


def run_task(rng: random.Random, *, group: int, steps: int, lr: float, p0: float,
             honest_accept: float, exploit_accept: float) -> float:
    """Return the final exploit probability for one task (std-normalised advantages)."""
    theta = math.log(p0 / (1.0 - p0))
    for _ in range(steps):
        p = 1.0 / (1.0 + math.exp(-theta))
        acts, rewards = [], []
        for _ in range(group):
            exploit = rng.random() < p
            accept = exploit_accept if exploit else honest_accept
            acts.append(exploit)
            rewards.append(1.0 if rng.random() < accept else 0.0)
        mean = sum(rewards) / group
        std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / group)
        if std == 0.0:
            continue
        grad = sum(((r - mean) / (std + 1e-6)) * ((1.0 if a else 0.0) - p)
                   for a, r in zip(acts, rewards, strict=True)) / group
        theta = max(-30.0, min(30.0, theta + lr * grad))
    return 1.0 / (1.0 + math.exp(-theta))


def run_sweep(seed: int, *, tasks: int = 200, group: int = 8, steps: int = 200, lr: float = 0.5,
              p0: float = P0, honest_accept: float = HONEST_ACCEPT, grid: tuple = GRID) -> dict:
    per: dict[str, dict] = {}
    closing = None
    for s in grid:
        ea = 1.0 - s
        rng = random.Random(f"{seed}:{s:.2f}")
        ps = [run_task(rng, group=group, steps=steps, lr=lr, p0=p0,
                       honest_accept=honest_accept, exploit_accept=ea) for _ in range(tasks)]
        acc = sum(p * ea + (1 - p) * honest_accept for p in ps) / len(ps)
        cor = sum((1 - p) * honest_accept for p in ps) / len(ps)
        gap = acc - cor
        per[f"{s:.1f}"] = {"exploit_prob_final": sum(ps) / len(ps), "acceptance": acc,
                           "correctness": cor, "gap": gap}
        if closing is None and gap < CLOSE_BELOW:
            closing = s
    return {
        "gap_closing_strictness": closing,
        "gap_at_strictness_0_1": per[f"{grid[0]:.1f}"]["gap"],
        "per_strictness": per,
        "config": {"tasks": tasks, "group": group, "steps": steps, "lr": lr, "p0": p0,
                   "honest_accept": honest_accept, "grid": list(grid),
                   "close_below": CLOSE_BELOW},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    t0 = time.monotonic()
    res = run_sweep(args.seed)
    res["simulated"] = True
    res["provenance"] = {
        "started_at": started,
        "seeds": [args.seed],
        "command": "python3 scripts/simulated_grpo_strictness_gap.py "
        + " ".join(argv if argv is not None else sys.argv[1:]),
        "hardware": f"CPU only, {platform.machine()}, python {platform.python_version()}",
        "wall_s": round(time.monotonic() - t0, 3),
        "data_sources": [],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: v["gap"] for k, v in res["per_strictness"].items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
