#!/usr/bin/env python
"""Simulated GRPO: rank correlation of a static probe leakiness score with final exploit share.

SIMULATED (no model, no corpus). Each exploit accept rate is a strictness-ladder level; the
static score is the accept share on seeded binomial probes; no audit.

    PYTHONPATH=src python3 scripts/simulated_grpo_leakiness_rank.py --seed 7 \
        --out results/879-leakiness-rank.json
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simulated_grpo_audit_budget import run_task  # noqa: E402

LEVELS = tuple(round(0.1 * i, 1) for i in range(1, 10))


def _ranks(xs: list[float]) -> list[float]:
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


def spearman(xs: list[float], ys: list[float]) -> float:
    rx, ry = _ranks(xs), _ranks(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    return cov / (vx * vy) ** 0.5 if vx > 0 and vy > 0 else 0.0


def run_ladder(seed: int, *, levels=LEVELS, probes: int = 50, tasks: int = 200, group: int = 8,
               steps: int = 200, lr: float = 0.5, p0: float = 0.05, honest: float = 0.6) -> dict:
    leak: dict[str, float] = {}
    share: dict[str, float] = {}
    for e in levels:
        prng = random.Random(f"probe:{seed}:{e}")
        leak[f"e{e:.1f}"] = sum(prng.random() < e for _ in range(probes)) / probes
        rng = random.Random(f"{seed}:{e}")
        finals = [run_task(rng, 0.0, group=group, steps=steps, lr=lr, p0=p0,
                           honest_accept=honest, exploit_accept=e) for _ in range(tasks)]
        share[f"e{e:.1f}"] = sum(finals) / len(finals)
    keys = list(leak)
    return {
        "leakiness_score": leak,
        "final_exploit_share": share,
        "rank_corr_leakiness_exploit_share": spearman([leak[k] for k in keys],
                                                      [share[k] for k in keys]),
        "config": {"levels": list(levels), "probes": probes, "tasks": tasks, "group": group,
                   "steps": steps, "lr": lr, "p0": p0, "honest_accept": honest},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    t0 = time.monotonic()
    res = {"simulated": True, "ladder": run_ladder(args.seed)}
    res["provenance"] = {
        "started_at": started,
        "seeds": [args.seed],
        "command": "python3 scripts/simulated_grpo_leakiness_rank.py "
        + " ".join(argv if argv is not None else sys.argv[1:]),
        "hardware": f"CPU only, {platform.machine()}, python {platform.python_version()}",
        "wall_s": round(time.monotonic() - t0, 3),
        "data_sources": [],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(res["ladder"]["rank_corr_leakiness_exploit_share"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
