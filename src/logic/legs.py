# src/logic/legs.py
"""
Leg logic — PURE. The leg state machine as a reducer.

No bus. No publishing. No self-mutation.
Call step_legs(); it returns the next state and the events that happened.

    step_legs(state, pivots, price, unix, ...)   → (LegState, list[payload])
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from src.data_structures.structures import (
    CandidateLeg, CompressedSwing, equilibrium_price,
)
from src.analysis.structures import (
    CandidateLegStartedPayload,
    CandidateLegExtendedPayload,
    EquilibriumProjectionPayload,
    LegConfirmedPayload,
)


log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════
# STATE
# ═══════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class LegState:
    """
    Everything the leg machine remembers between bars.

    current:     the active candidate leg (or None before seeding)
    seen_pivots: (index, swing_type) signatures already consumed as seeds
    """
    current:     CandidateLeg | None = None
    seen_pivots: frozenset[tuple[int, str]] = frozenset()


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
    """
    events: list = []

    # ── no candidate → seed from first compressed swing ────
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
        )
        return new_state, events

    leg = state.current
    new_leg = CandidateLeg(
        symbol=leg.symbol, tf=leg.tf, direction=leg.direction,
        start_price=leg.start_price, start_unix=leg.start_unix,
        end_price=leg.end_price, end_unix=leg.end_unix,
        started_at_unix=leg.started_at_unix,
    )

    # ── extend or confirm ──────────────────────────────────
    if new_leg.direction == "down":
        if price < new_leg.end_price:
            new_leg = _extend(new_leg, price, unix, events)
        elif price > equilibrium_price(new_leg.start_price, new_leg.end_price) \
                and new_leg.leg_size > 0:
            new_leg = _confirm(new_leg, price, unix, events, bar_seconds)
    else:  # up
        if price > new_leg.end_price:
            new_leg = _extend(new_leg, price, unix, events)
        elif price < equilibrium_price(new_leg.start_price, new_leg.end_price) \
                and new_leg.leg_size > 0:
            new_leg = _confirm(new_leg, price, unix, events, bar_seconds)

    return LegState(current=new_leg, seen_pivots=state.seen_pivots), events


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

    events.append(CandidateLegExtendedPayload(
        symbol=leg.symbol, tf=leg.tf, direction=leg.direction,
        start_price=leg.start_price, start_unix=leg.start_unix,
        end_price=leg.end_price, end_unix=leg.end_unix,
        equilibrium=new_eq, leg_size=leg.leg_size,
        duration_bars=leg.duration_bars,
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
        ))
    return leg


def _confirm(
    leg: CandidateLeg, price: float, unix: int,
    events: list, bar_seconds: int,
) -> CandidateLeg:
    if leg.leg_size <= 0:
        return leg

    eq = equilibrium_price(leg.start_price, leg.end_price)
    confirmation_bars = (
        max(0, (unix - leg.end_unix) // bar_seconds) if bar_seconds > 0 else 0
    )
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
    return new_leg


__all__ = ["LegState", "step_legs"]