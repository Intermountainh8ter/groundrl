#!/usr/bin/env python
"""Rare-mode miss share among mixed-reward groups vs group size, SIMULATED (no model).

    python3 scripts/rare_miss.py --group-sizes 2 4 8 16 --groups 20000 --r-low 0.01 \
        --r-high 0.05 --c-low 0.2 --c-high 0.8 --seed 7 \
        --out results/1557-rare-miss-vs-group-size.json
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from groundrl.rare_miss import run_rare_miss  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--group-sizes", type=int, nargs="+", default=[2, 4, 8, 16])
    ap.add_argument("--groups", type=int, default=20000)
    ap.add_argument("--r-low", type=float, default=0.01)
    ap.add_argument("--r-high", type=float, default=0.05)
    ap.add_argument("--c-low", type=float, default=0.2)
    ap.add_argument("--c-high", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    t0 = time.monotonic()
    res = run_rare_miss(args.group_sizes, args.groups, args.r_low, args.r_high,
                        args.c_low, args.c_high, args.seed)
    res["provenance"] = {
        "started_at": started,
        "seeds": [args.seed],
        "command": "python3 scripts/rare_miss.py "
        + " ".join(argv if argv is not None else sys.argv[1:]),
        "hardware": f"CPU only, {platform.machine()}, python {platform.python_version()}",
        "wall_s": round(time.monotonic() - t0, 3),
        "data_sources": [{"url": "none (synthetic draws from seeded uniform distributions)",
                          "license": "n/a"}],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
