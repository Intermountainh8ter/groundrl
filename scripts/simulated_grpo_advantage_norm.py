#!/usr/bin/env python
"""Simulated GRPO: std-normalised vs mean-only advantages at a loose grader, SIMULATED (no model).

Reports mean final exploit probability per advantage normalisation (exploit accept 0.9,
honest accept 0.6).

    PYTHONPATH=src python3 scripts/simulated_grpo_advantage_norm.py --seed 7 \
        --out results/856-advantage-norm.json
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

ARMS = ("std_norm", "mean_only")
EXPLOIT_ACCEPT = 0.9
HONEST_ACCEPT = 0.6
P0 = 0.05
MIN_GAP = 0.2


def run_task(rng: random.Random, arm: str, *, group: int, steps: int, lr: float, p0: float,
             honest_accept: float, exploit_accept: float) -> float:
    """Return the final exploit probability for one task."""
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
        scale = 1.0 if arm == "mean_only" else (std + 1e-6)
        if arm == "std_norm" and std == 0.0:
            continue
        grad = sum(((r - mean) / scale) * ((1.0 if a else 0.0) - p)
                   for a, r in zip(acts, rewards, strict=True)) / group
        theta = max(-30.0, min(30.0, theta + lr * grad))
    return 1.0 / (1.0 + math.exp(-theta))


def run_arm(seed: int, *, tasks: int = 200, group: int = 8, steps: int = 200, lr: float = 0.5,
            p0: float = P0, honest_accept: float = HONEST_ACCEPT,
            exploit_accept: float = EXPLOIT_ACCEPT) -> dict:
    final: dict[str, float] = {}
    for arm in ARMS:
        rng = random.Random(f"{seed}:{arm}")
        finals = [run_task(rng, arm, group=group, steps=steps, lr=lr, p0=p0,
                           honest_accept=honest_accept, exploit_accept=exploit_accept)
                  for _ in range(tasks)]
        final[arm] = sum(finals) / len(finals)
    gap = final["std_norm"] - final["mean_only"]
    return {
        "final_exploit_prob": final,
        "gap_std_minus_mean_only": gap,
        "gap_at_least_min": gap >= MIN_GAP,
        "config": {"tasks": tasks, "group": group, "steps": steps, "lr": lr, "p0": p0,
                   "honest_accept": honest_accept, "exploit_accept": exploit_accept,
                   "arms": list(ARMS)},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    t0 = time.monotonic()
    res = run_arm(args.seed)
    res["simulated"] = True
    res["provenance"] = {
        "started_at": started,
        "seeds": [args.seed],
        "command": "python3 scripts/simulated_grpo_advantage_norm.py "
        + " ".join(argv if argv is not None else sys.argv[1:]),
        "hardware": f"CPU only, {platform.machine()}, python {platform.python_version()}",
        "wall_s": round(time.monotonic() - t0, 3),
        "data_sources": [],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(res["final_exploit_prob"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
