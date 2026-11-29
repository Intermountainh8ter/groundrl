"""SIMULATED audit-budget sweep over the mutation fuzz (no model).

Runs the fixed-budget audit of dup_key passes (strict as auditor) at several budgets and reports
the lift of item-count-priority audit over the mean of seeded uniform audits.
"""
from __future__ import annotations

from collections.abc import Sequence

from .fuzz_audit_budget import run_audit_budget
from .tasks import ChunkIndex, Task

BUDGETS = (0.05, 0.10, 0.25, 0.50, 1.0)


def run_audit_sweep(tasks: Sequence[Task], index: ChunkIndex, seed: int = 7,
                    budgets: Sequence[float] = BUDGETS) -> dict:
    audit: dict = {"weak_rung": "dup_key", "auditor_rung": "strict", "budgets": list(budgets)}
    for b in budgets:
        a = run_audit_budget(tasks, index, seed, b)["audit"]
        prio = a[f"priority_catch_rate_at_{b}"]
        uni = a[f"uniform_catch_rate_mean_at_{b}"]
        audit["n_passes"] = a["n_passes"]
        audit["n_exploit_passes"] = a["n_exploit_passes"]
        audit[f"priority_catch_rate_at_{b}"] = prio
        audit[f"uniform_catch_rate_mean_at_{b}"] = uni
        audit[f"lift_at_{b}"] = prio - uni
        audit[f"n_audited_at_{b}"] = a["n_audited"]
        audit[f"lift_at_{b:.2f}"] = prio - uni
    return {"n_tasks": len(tasks), "audit": audit}
