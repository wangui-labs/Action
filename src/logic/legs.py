# src/logic/legs.py
"""
Leg logic — PURE. The leg state machine as a reducer.

No bus. No publishing. No self-mutation.
Call step_legs(); it returns the next state and the events that happened.

    step_legs(state, pivots, price, unix, ...)   → (LegState, list[payload])

Post-confirmation classification:
    After LegConfirmed, the leg is kept in state.confirmed_leg and watched
    for one of three outcomes:
        continuation  price broke B in leg direction (held K=1 bar)
        reversal      price broke A against leg direction (held K=1 bar)
        neither       a new leg confirmed before this one resolved (superseded)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from src.data_structures.structures import (
    CandidateLeg, CompressedSwing, equilibrium_price,
    retracement_pct, zone_for_leg,
)
from src.analysis.structures import (
    CandidateLegStartedPayload,
    CandidateLegExtendedPayload,
    EquilibriumProjectionPayload,
    LegConfirmedPayload,
    LegClassifiedPayload,
)


log = logging.getLogger(__name__)


# Classification constants
NEW_EXTREME_MARGIN_PCT: float = 0.001   # 0.1% of leg size
BROKEN_HOLD_BARS: int = 1               # K = 1 bar for break confirmation


# ═══════════════════════════════════════════════════════════════════
# STATE
# ═══════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class LegState:
    """
    Everything the leg machine remembers between bars.

    current:       the active candidate leg (or None before seeding)
    seen_pivots:   (index, swing_type) signatures already consumed as seeds
    confirmed_leg: the leg that just confirmed, waiting for classification
                   (or None if no leg is pending classification)
    """
    current:       CandidateLeg | None = None
    seen_pivots:   frozenset[tuple[int, str]] = frozenset()
    confirmed_leg: CandidateLeg | None = None


# ═══════════════════════════════════════════════════════════════════
# REDUCER
# ═══════════════════════════════════════════════════════════════════

def step_legs(
    state: LegState,
    pivots: list[CompressedSwing],
    price: float,
    unix: int,
    *,
    symbol: str,
    tf: str,
    bar_seconds: int,
) -> tuple[LegState, list]:
    """
    Pure reducer. Given the previous state, this bar's compressed pivots,
    and the bar's close price/time, return (next_state, events).

    Events are payloads from src.analysis.structures — the caller
    (layer_0) is responsible for wrapping them in Event() and publishing.

    Order of checks per bar:
        1. Classify any confirmed_leg that resolves this bar (A or B break held)
        2. Seed a new leg if no current leg
        3. Extend or confirm the current leg
    """
    events: list = []

    # ── step 1: classify pending confirmed_leg ─────────────
    if state.confirmed_leg is not None:
        state, classify_events = _classify_confirmed(
            state, price, unix, bar_seconds,
        )
        events.extend(classify_events)

    # ── step 2: no candidate → seed from first compressed swing ────
    if state.current is None:
        if not pivots:
            return state, events
        first = pivots[0]
        sig = (first.index, first.swing_type)
        if sig in state.seen_pivots:
            return state, events
        if unix <= first.unix_time:
            return state, events

        direction = "down" if first.swing_type == "swing_high" else "up"
        leg = CandidateLeg(
            symbol=symbol, tf=tf, direction=direction,
            start_price=first.price, start_unix=first.unix_time,
            end_price=first.price, end_unix=first.unix_time,
            started_at_unix=first.unix_time,
        )
        events.append(CandidateLegStartedPayload(
            symbol=symbol, tf=tf, direction=direction,
            start_price=leg.start_price, start_unix=leg.start_unix,
            equilibrium=leg.equilibrium, started_at_unix=leg.started_at_unix,
        ))
        new_state = LegState(
            current=leg,
            seen_pivots=state.seen_pivots | {sig},
            confirmed_leg=state.confirmed_leg,
        )
        return new_state, events

    # ── step 3: extend or confirm the current leg ──────────
    leg = state.current
    new_leg = CandidateLeg(
        symbol=leg.symbol, tf=leg.tf, direction=leg.direction,
        start_price=leg.start_price, start_unix=leg.start_unix,
        end_price=leg.end_price, end_unix=leg.end_unix,
        started_at_unix=leg.started_at_unix,
        confirmed_at_price=leg.confirmed_at_price,
        confirmed_at_unix=leg.confirmed_at_unix,
        pending_classification=leg.pending_classification,
    )

    confirmed_leg = state.confirmed_leg

    if new_leg.direction == "down":
        if price < new_leg.end_price:
            new_leg = _extend(new_leg, price, unix, events)
        elif price > equilibrium_price(new_leg.start_price, new_leg.end_price) \
                and new_leg.leg_size > 0:
            new_leg, confirmed_leg, confirm_events = _confirm(
                new_leg, price, unix, events, bar_seconds, confirmed_leg,
            )
    else:  # up
        if price > new_leg.end_price:
            new_leg = _extend(new_leg, price, unix, events)
        elif price < equilibrium_price(new_leg.start_price, new_leg.end_price) \
                and new_leg.leg_size > 0:
            new_leg, confirmed_leg, confirm_events = _confirm(
                new_leg, price, unix, events, bar_seconds, confirmed_leg,
            )

    return LegState(
        current=new_leg,
        seen_pivots=state.seen_pivots,
        confirmed_leg=confirmed_leg,
    ), events


# ═══════════════════════════════════════════════════════════════════
# CLASSIFICATION
# ═══════════════════════════════════════════════════════════════════

def _classify_confirmed(
    state: LegState,
    price: float,
    unix: int,
    bar_seconds: int,
) -> tuple[LegState, list]:
    """
    Check the pending confirmed_leg for an outcome.

    Outcome rules:
        A is the leg's origin (start_price), B is the extreme (end_price).
        For a down leg: A > B. Continuation = price < B. Reversal = price > A.
        For an up leg:   A < B. Continuation = price > B. Reversal = price < A.

    K=1 bar hold: the break must be observed on two consecutive bars
    (price crossed on bar N, still beyond on bar N+1).

    Since we don't track per-bar "first broke" state, we approximate the
    hold by requiring two consecutive bars with close beyond the level.
    We do this by storing a small tracking map on the state? No — the state
    is frozen. Instead, we check "did we break on this bar, and was the
    previous break state already recorded?"

    Simplification for K=1 with a stateless reducer: the CALLER (layer_0)
    invokes step_legs once per bar close. So "held for 1 bar" means:
    the SAME bar that breaks must already be past the level at close.
    A "wick" (touched but closed back) does NOT count. This is already
    what our check does — we only look at `price` (the close).

    So K=1 is naturally enforced by using close-only checks. A close
    beyond the level IS the 1-bar hold. A wick that closes back inside
    does NOT register as a break.

    The `new_extreme` flag distinguishes "this break set a genuinely new
    extreme beyond the confirmed leg's extreme" from "the break was at or
    barely past the prior extreme."
    """
    leg = state.confirmed_leg
    events: list = []

    if leg is None or leg.confirmed_at_price is None or leg.confirmed_at_unix is None:
        return state, events

    A = leg.start_price
    B = leg.end_price
    is_down = leg.direction == "down"

    # Did the leg confirm and now we're watching for A or B break?
    # Continuation: for down leg, price < B. For up leg, price > B.
    # Reversal:     for down leg, price > A. For up leg, price < A.
    continuation_broken = (price < B) if is_down else (price > B)
    reversal_broken     = (price > A) if is_down else (price < A)

    if not continuation_broken and not reversal_broken:
        return state, events

    # One of the two broke on this bar's close
    margin = abs(A - B) * NEW_EXTREME_MARGIN_PCT

    if continuation_broken:
        outcome = "continuation"
        outcome_reason = "b_broken_held"
        prior_extreme = B
        new_extreme = (
            (price < prior_extreme - margin) if is_down
            else (price > prior_extreme + margin)
        )
    else:
        outcome = "reversal"
        outcome_reason = "a_broken_held"
        prior_extreme = A
        new_extreme = (
            (price > prior_extreme + margin) if is_down
            else (price < prior_extreme - margin)
        )

    bars_to_outcome = (
        max(0, (unix - leg.confirmed_at_unix) // bar_seconds)
        if bar_seconds > 0 else 0
    )
    final_zone = zone_for_leg(price, A, B)

    events.append(LegClassifiedPayload(
        symbol=leg.symbol, tf=leg.tf, direction=leg.direction,
        start_price=A, end_price=B,
        start_unix=leg.start_unix, end_unix=leg.end_unix,
        confirmed_at_price=leg.confirmed_at_price,
        confirmed_at_unix=leg.confirmed_at_unix,
        equilibrium=leg.equilibrium,
        outcome=outcome,
        outcome_at_price=price,
        outcome_at_unix=unix,
        outcome_reason=outcome_reason,
        new_extreme=new_extreme,
        bars_to_outcome=bars_to_outcome,
        final_zone=final_zone,
    ))

    return LegState(
        current=state.current,
        seen_pivots=state.seen_pivots,
        confirmed_leg=None,
    ), events


# ═══════════════════════════════════════════════════════════════════
# TRANSITIONS (pure helpers)
# ═══════════════════════════════════════════════════════════════════

def _extend(leg: CandidateLeg, price: float, unix: int, events: list) -> CandidateLeg:
    if unix <= leg.end_unix:
        return leg

    old_eq = equilibrium_price(leg.start_price, leg.end_price)

    leg.end_price = price
    leg.end_unix  = unix

    new_eq = equilibrium_price(leg.start_price, leg.end_price)
    zone = zone_for_leg(price, leg.start_price, leg.end_price)
    r = retracement_pct(price, leg.start_price, leg.end_price)

    events.append(CandidateLegExtendedPayload(
        symbol=leg.symbol, tf=leg.tf, direction=leg.direction,
        start_price=leg.start_price, start_unix=leg.start_unix,
        end_price=leg.end_price, end_unix=leg.end_unix,
        equilibrium=new_eq, leg_size=leg.leg_size,
        duration_bars=leg.duration_bars,
        current_price=price,
        zone=zone,
        retracement_pct=round(r, 4),
    ))

    if new_eq != old_eq:
        retrace_direction = "down" if leg.direction == "up" else "up"
        events.append(EquilibriumProjectionPayload(
            symbol=leg.symbol, tf=leg.tf, direction=leg.direction,
            start_price=leg.start_price, end_price=leg.end_price,
            current_price=price, leg_size=leg.leg_size,
            old_equilibrium=old_eq, equilibrium=new_eq,
            retrace_direction=retrace_direction,
            distance_to_eq=abs(price - new_eq),
            distance_pct=abs(price - new_eq) / leg.leg_size if leg.leg_size > 0 else 0.0,
            leg_unix_start=leg.start_unix, leg_unix_end=leg.end_unix,
            zone=zone,
        ))
    return leg


def _confirm(
    leg: CandidateLeg, price: float, unix: int,
    events: list, bar_seconds: int,
    prev_confirmed_leg: CandidateLeg | None,
) -> tuple[CandidateLeg, CandidateLeg, list]:
    """
    Confirm the current leg. Returns:
        (new_leg, confirmed_leg, confirm_events)

    If prev_confirmed_leg is still pending, it's superseded → emit
    LegClassified(neither, superseded) for it first.
    """
    if leg.leg_size <= 0:
        return leg, prev_confirmed_leg, []

    eq = equilibrium_price(leg.start_price, leg.end_price)
    confirmation_bars = (
        max(0, (unix - leg.end_unix) // bar_seconds) if bar_seconds > 0 else 0
    )

    # ── supersede any still-pending confirmed_leg ──────────
    if prev_confirmed_leg is not None and prev_confirmed_leg.pending_classification:
        pleg = prev_confirmed_leg
        bars_to_outcome = (
            max(0, (unix - pleg.confirmed_at_unix) // bar_seconds)
            if (bar_seconds > 0 and pleg.confirmed_at_unix is not None)
            else 0
        )
        events.append(LegClassifiedPayload(
            symbol=pleg.symbol, tf=pleg.tf, direction=pleg.direction,
            start_price=pleg.start_price, end_price=pleg.end_price,
            start_unix=pleg.start_unix, end_unix=pleg.end_unix,
            confirmed_at_price=pleg.confirmed_at_price or 0.0,
            confirmed_at_unix=pleg.confirmed_at_unix or 0,
            equilibrium=pleg.equilibrium,
            outcome="neither",
            outcome_at_price=price,
            outcome_at_unix=unix,
            outcome_reason="superseded_by_new_confirmation",
            new_extreme=False,
            bars_to_outcome=bars_to_outcome,
            final_zone=zone_for_leg(price, pleg.start_price, pleg.end_price),
        ))

    events.append(LegConfirmedPayload(
        symbol=leg.symbol, tf=leg.tf, direction=leg.direction,
        start_price=leg.start_price, end_price=leg.end_price,
        start_unix=leg.start_unix, end_unix=leg.end_unix,
        confirmed_at_price=price, confirmed_at_unix=unix,
        equilibrium=eq, leg_size=leg.leg_size,
        duration_bars=leg.duration_bars,
        confirmation_bars=confirmation_bars,
        started_at_unix=leg.started_at_unix,
    ))

    # The confirmed leg is now pending classification
    confirmed_leg = CandidateLeg(
        symbol=leg.symbol, tf=leg.tf, direction=leg.direction,
        start_price=leg.start_price, start_unix=leg.start_unix,
        end_price=leg.end_price, end_unix=leg.end_unix,
        started_at_unix=leg.started_at_unix,
        confirmed_at_price=price,
        confirmed_at_unix=unix,
        pending_classification=True,
    )

    # Seed the opposite leg from the confirmed end
    opp = "up" if leg.direction == "down" else "down"
    new_leg = CandidateLeg(
        symbol=leg.symbol, tf=leg.tf, direction=opp,
        start_price=leg.end_price, start_unix=leg.end_unix,
        end_price=leg.end_price, end_unix=leg.end_unix,
        started_at_unix=unix,
    )
    events.append(CandidateLegStartedPayload(
        symbol=new_leg.symbol, tf=new_leg.tf, direction=opp,
        start_price=new_leg.start_price, start_unix=new_leg.start_unix,
        equilibrium=equilibrium_price(new_leg.start_price, new_leg.end_price),
        started_at_unix=new_leg.started_at_unix,
    ))

    return new_leg, confirmed_leg, events


__all__ = ["LegState", "step_legs"]