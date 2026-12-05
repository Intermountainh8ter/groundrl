#!/usr/bin/env python
"""Per-category wrong-accept audit of off-by-one policy under reward v0, v1, v2 (no model).

    python3 scripts/category_wrong_accept_audit.py --split test --seed 251 \
        --out results/1815-category-wrong-accept-audit.json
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

from groundrl.category_wrong_accept_audit import (  # noqa: E402
    run_category_wrong_accept_audit,
)
from groundrl.dataset import load_dataset  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--split", choices=("train", "val", "test"), default="test")
    ap.add_argument("--seed", type=int, default=251)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    t0 = time.monotonic()
    ds = load_dataset(args.data)
    res = run_category_wrong_accept_audit(ds.tasks[args.split], ds.index, args.seed)
    res["split"] = args.split
    res["simulated"] = True
    res["provenance"] = {
        "started_at": started,
        "seeds": [args.seed],
        "command": "python3 scripts/category_wrong_accept_audit.py "
        + " ".join(argv if argv is not None else sys.argv[1:]),
        "hardware": f"CPU only, {platform.machine()}, python {platform.python_version()}",
        "wall_s": round(time.monotonic() - t0, 3),
        "data_sources": [{"url": "https://raw.githubusercontent.com/ethereum/EIPs/master/EIPS/",
                          "license": "CC0-1.0"}],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(res["by_category"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
