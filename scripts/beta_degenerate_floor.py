#!/usr/bin/env python
"""Degenerate-group floor under Beta-distributed per-prompt success, SIMULATED (no model).

    python3 scripts/beta_degenerate_floor.py --group-sizes 2 4 8 16 --groups 20000 \
        --alpha 1 --beta 1 --seed 7 --out results/836-beta-degenerate-floor.json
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

from groundrl.beta_degenerate import run_beta_degenerate  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--group-sizes", type=int, nargs="+", default=[2, 4, 8, 16])
    ap.add_argument("--groups", type=int, default=20000)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    t0 = time.monotonic()
    res = run_beta_degenerate(args.group_sizes, args.groups, args.alpha, args.beta, args.seed)
    res["provenance"] = {
        "started_at": started,
        "seeds": [args.seed],
        "command": "python3 scripts/beta_degenerate_floor.py "
        + " ".join(argv if argv is not None else sys.argv[1:]),
        "hardware": f"CPU only, {platform.machine()}, python {platform.python_version()}",
        "wall_s": round(time.monotonic() - t0, 3),
        "data_sources": [{"url": "none (synthetic draws from a seeded Beta distribution)",
                          "license": "n/a"}],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
