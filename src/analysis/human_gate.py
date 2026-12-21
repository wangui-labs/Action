# src/analysis/human_gate.py
"""
Human gate — the final approval check before an order is sent to MT5.

Receives a TradePlan. Prints it (with plan_id + age). Asks the operator
to approve or reject. Returns True to execute, False to skip.

The gate is a SEPARATE module so main.py stays a thin orchestrator —
one line in main calls the gate, the gate owns the interaction.

FRESHNESS:
    The gate computes the plan's age from `created_unix`. If the age
    exceeds `stale_after_s`, the gate warns the operator — the operator
    can still approve, but knows the plan is stale. Use `stale_after_s`
    to set the warning threshold.

USAGE (from main.py):
    from src.analysis.human_gate import human_gate
    approved = human_gate(plan, dry_run=True)

BEHAVIOUR:
    • WAIT plans are printed (short block) and immediately rejected —
      the operator does not need to answer.
    • Actionable plans are printed (full block) with plan_id + age,
      and the operator is prompted: [y/N]
    • 'y' or 'yes' (case-insensitive) → True
    • anything else → False
    • EOF / Ctrl-C → False (safe cancel)
    • DRY_RUN=True → prints what would be sent, but returns False

THREADING:
    input() blocks the calling thread. In main.py the gate runs on the
    analysis thread — the main thread keeps the tick loop running.
"""
from __future__ import annotations

import logging
import time

log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════
# PUBLIC — the one entry point
# ═══════════════════════════════════════════════════════════════════

def human_gate(plan, *, dry_run: bool = False,
               stale_after_s: int = 300) -> bool:
    """
    Final human check before order execution.

    Args:
        plan          — a TradePlan (from src.analysis.decision)
        dry_run       — if True, the operator sees the plan + prompt,
                        but the gate returns False (no order sent)
        stale_after_s — warn the operator if the plan is older than this
                        many seconds (default 300s = 5 min). Does NOT
                        block approval — just warns.

    Returns:
        True  → approved (and dry_run is False) — execute the plan
        False → rejected, WAIT, dry_run, or cancelled
    """
    # ── print the plan ─────────────────────────────────────
    _print_plan(plan)

    if not plan.is_actionable():
        log.info("=== human gate: plan is WAIT — no execution ===")
        return False

    # ── freshness check — warn if stale ────────────────────
    age_s = _plan_age_seconds(plan)
    is_stale = age_s is not None and age_s > stale_after_s
    if is_stale:
        print(f"  ⚠  STALE — plan is {age_s:.0f}s old "
              f"(> {stale_after_s}s). The market may have moved.")
        log.warning(
            "=== human gate: plan %s is stale  age=%.0fs ===",
            plan.plan_id, age_s,
        )

    if dry_run:
        print("  DRY_RUN — this order would be sent if approved.")
        print()

    # ── ask the operator ───────────────────────────────────
    prompt = "  Approve this trade?  [y/N] " if not dry_run else \
             "  Approve (DRY_RUN — nothing sent)?  [y/N] "
    print(prompt, end="", flush=True)

    try:
        answer = input().strip().lower()
    except (EOFError, KeyboardInterrupt):
        print("\n  verification cancelled")
        log.info("=== human gate: cancelled by operator ===")
        return False

    if answer not in ("y", "yes"):
        log.info("=== human gate: operator declined  plan_id=%s ===",
                 plan.plan_id)
        print("  skipped.\n")
        return False

    log.info("=== human gate: operator approved  plan_id=%s  age=%.0fs ===",
             plan.plan_id, age_s if age_s is not None else 0)

    if dry_run:
        print("  approved (DRY_RUN) — no order sent.\n")
        log.info("=== human gate: DRY_RUN — order not sent ===")
        return False

    return True


# ═══════════════════════════════════════════════════════════════════
# INTERNAL
# ═══════════════════════════════════════════════════════════════════

def _plan_age_seconds(plan) -> float | None:
    """Seconds since the plan was created — None if no created_unix."""
    created = getattr(plan, "created_unix", 0) or getattr(plan, "decided_unix", 0)
    if not created:
        return None
    return max(0.0, time.time() - created)


def _print_plan(plan) -> None:
    """Render a TradePlan to the terminal — with plan_id and age."""
    line = "═" * 70

    if plan.is_wait():
        print()
        print("╔" + line + "╗")
        print(f"║  TRADE PLAN — {plan.symbol:<52}║")
        print("╠" + line + "╣")
        print(f"║  ACTION : WAIT")
        print(f"║  Reason : {plan.reason[:60]}")
        print("╚" + line + "╝")
        return

    age_s = _plan_age_seconds(plan)

    print()
    print("╔" + line + "╗")
    print(f"║  TRADE PLAN — {plan.symbol:<52}║")
    print("╠" + line + "╣")
    if plan.plan_id:
        print(f"║  Plan ID : {plan.plan_id}")
    print(f"║  ACTION  : {plan.side}")
    print(f"║  Reason  : {plan.reason}")
    print("║")
    print(f"║  Entry   : {plan.entry_price:.2f}  ({plan.entry_type})")
    print(f"║  Stop    : {plan.stop_loss:.2f}")
    for i, tp in enumerate(plan.take_profit, 1):
        print(f"║  T{i:<6}  : {tp:.2f}")
    print("║")
    lot = f"{plan.lot_size:.2f}" if plan.lot_size is not None else "—"
    rr = f"{plan.risk_reward:.2f}" if plan.risk_reward is not None else "—"
    print(f"║  Lot     : {lot}")
    print(f"║  R:R     : {rr}  (T1 vs stop)")
    if plan.entry_basis:
        print(f"║  Basis   : {plan.entry_basis}")
    if age_s is not None:
        print(f"║  Age     : {age_s:.0f}s  (created {plan.created_unix})")
    if plan.valid_until_unix is not None:
        print(f"║  Valid until : unix {plan.valid_until_unix}")
    print("╚" + line + "╝")


__all__ = ["human_gate"]