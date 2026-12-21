# src/logic/consolidation.py
"""
Consolidation — forward-looking range tracker (pure logic).

Uses SwingPair objects from data_structures.structures. SwingPair
exposes: low_node, high_node, range_low, range_high, range_width,
anchor_node, anchor_index, anchor_unix.

RULES
─────
1. Swing pairs are checked in order: a-b → b-c → c-d → ...
2. A pair with range > max_range_pips is rejected before candle work.
3. Counting begins only after the pair's anchor.
4. Body inside = range_low ≤ min(open, close) and max(open, close) ≤ range_high.
5. Forms after min_candles_inside inside candles (default 8).
6. Wicks outside don't break the range if the body stays inside — recorded.
7. Breakout requires exit_hold_bars consecutive closes on the SAME side.
8. Only one active range at a time. Next pair on the bar after fail/exit.

EVENT KINDS
───────────
pair_checked — accepted / width_reject / invalid_range
started      — a pair became a candidate
formed       — candidate reached min_candles_inside inside candles
failed       — early_exit / stagnated
exited       — confirmed range broke out (same-side closes)
"""
from __future__ import annotations

import logging
from dataclasses import replace
from typing import Optional, Sequence

from src.data_structures.structures import (
    Candle,
    CloseEvent,
    ConsolidationEvent,
    ConsolidationRecord,
    SwingPair,
    WickEvent,
)


log = logging.getLogger(__name__)


# ── Configuration defaults ─────────────────────────────────────────
DEFAULT_MAX_RANGE_PIPS = 60.0
DEFAULT_MIN_CANDLES_INSIDE = 8
DEFAULT_EXIT_HOLD_BARS = 2
DEFAULT_MAX_CANDIDATE_BARS = 30


# ═══════════════════════════════════════════════════════════════════
# Consolidation tracker
# ═══════════════════════════════════════════════════════════════════

class ConsolidationTracker:
    """
    Forward-looking consolidation tracker for one symbol/timeframe.

    Input: on_bar(closed_bar, ordered_swing_pairs)

    Behavior:
        • Checks pairs in order — one active range at a time.
        • Does not inspect later pairs while a range is active.
        • Counts candles only after pair.anchor_index / anchor_unix.
        • Begins next pair on the bar after failure/exit.
    """

    def __init__(
        self,
        *,
        symbol: str,
        tf: str,
        pip_size: float = 1.0,
        max_range_pips: float = DEFAULT_MAX_RANGE_PIPS,
        min_candles_inside: float = DEFAULT_MIN_CANDLES_INSIDE,
        exit_hold_bars: int = DEFAULT_EXIT_HOLD_BARS,
        max_candidate_bars: int = DEFAULT_MAX_CANDIDATE_BARS,
    ):
        if pip_size <= 0:
            raise ValueError("pip_size must be greater than zero")
        if max_range_pips <= 0:
            raise ValueError("max_range_pips must be greater than zero")
        if min_candles_inside <= 0:
            raise ValueError("min_candles_inside must be greater than zero")
        if exit_hold_bars <= 0:
            raise ValueError("exit_hold_bars must be greater than zero")
        if max_candidate_bars <= 0:
            raise ValueError("max_candidate_bars must be greater than zero")

        self.symbol = symbol
        self.tf = tf
        self.pip_size = pip_size
        self.max_range_pips = max_range_pips
        self.min_candles_inside = min_candles_inside
        self.exit_hold_bars = exit_hold_bars
        self.max_candidate_bars = max_candidate_bars

        self._state: str = "IDLE"
        self._active: Optional[ConsolidationRecord] = None
        self._cursor: int = 0

    # ── Read-only state ─────────────────────────────────────────
    @property
    def active_range(self) -> Optional[ConsolidationRecord]:
        return self._active

    @property
    def is_ranging(self) -> bool:
        return self._state == "CONFIRMED" and self._active is not None

    @property
    def state(self) -> str:
        return self._state

    @property
    def cursor(self) -> int:
        return self._cursor

    # ══════════════════════════════════════════════════════════
    # Public: one closed candle in, events out
    # ══════════════════════════════════════════════════════════
    def on_bar(
        self,
        bar: Candle,
        pairs: Sequence[SwingPair],
    ) -> list[ConsolidationEvent]:
        """Process one closed candle. Returns the events for this bar."""
        if self._state == "IDLE":
            return self._try_start_next_pair(bar, pairs)

        if self._state == "CANDIDATE":
            event = self._advance_candidate(bar)
            return [event] if event is not None else []

        if self._state == "CONFIRMED":
            event = self._advance_confirmed(bar)
            return [event] if event is not None else []

        log.warning(
            "Unknown consolidation state for %s %s: %s",
            self.symbol, self.tf, self._state,
        )
        return []

    # ══════════════════════════════════════════════════════════
    # IDLE: check pairs in order
    # ══════════════════════════════════════════════════════════
    def _try_start_next_pair(
        self,
        bar: Candle,
        pairs: Sequence[SwingPair],
    ) -> list[ConsolidationEvent]:
        events: list[ConsolidationEvent] = []
        pairs_list = list(pairs)

        while self._cursor < len(pairs_list):
            pair_index = self._cursor
            pair = pairs_list[pair_index]

            anchor_index = pair.anchor_index
            anchor_unix = pair.anchor_unix

            # Wait until the bar after the anchor — don't advance the cursor
            if bar.index <= anchor_index or bar.unix_time <= anchor_unix:
                break

            range_low = pair.range_low
            range_high = pair.range_high
            range_price = pair.range_width
            range_pips = range_price / self.pip_size
            pair_label = _pair_label(pair_index)

            if range_price <= 0:
                events.append(self._pair_checked_event(
                    bar=bar, pair_index=pair_index, pair_label=pair_label,
                    range_low=range_low, range_high=range_high,
                    range_pips=range_pips,
                    anchor_index=anchor_index, anchor_unix=anchor_unix,
                    check_result="invalid_range",
                    reason="range_high_not_above_range_low",
                ))
                self._cursor += 1
                continue

            if range_pips > self.max_range_pips:
                events.append(self._pair_checked_event(
                    bar=bar, pair_index=pair_index, pair_label=pair_label,
                    range_low=range_low, range_high=range_high,
                    range_pips=range_pips,
                    anchor_index=anchor_index, anchor_unix=anchor_unix,
                    check_result="width_reject",
                    reason="range_exceeds_maximum",
                ))
                self._cursor += 1
                continue

            events.append(self._pair_checked_event(
                bar=bar, pair_index=pair_index, pair_label=pair_label,
                range_low=range_low, range_high=range_high,
                range_pips=range_pips,
                anchor_index=anchor_index, anchor_unix=anchor_unix,
                check_result="accepted", reason=None,
            ))
            events.append(self._start_candidate(
                pair=pair, pair_index=pair_index,
                pair_label=pair_label, bar=bar,
            ))
            break

        return events

    def _pair_checked_event(
        self, *, bar: Candle, pair_index: int, pair_label: str,
        range_low: float, range_high: float, range_pips: float,
        anchor_index: int, anchor_unix: int,
        check_result: str, reason: Optional[str],
    ) -> ConsolidationEvent:
        return ConsolidationEvent(
            kind="pair_checked",
            at_index=bar.index, at_unix=bar.unix_time,
            pair_index=pair_index, pair_label=pair_label,
            range_low=round(range_low, 5),
            range_high=round(range_high, 5),
            range_pips=round(range_pips, 2),
            anchor_index=anchor_index, anchor_unix=anchor_unix,
            check_result=check_result, reason=reason,
        )

    def _start_candidate(
        self, *, pair: SwingPair, pair_index: int,
        pair_label: str, bar: Candle,
    ) -> ConsolidationEvent:
        range_low = pair.range_low
        range_high = pair.range_high
        range_pips = pair.range_width / self.pip_size
        position, zone = _zone(bar.close, range_low, range_high)

        record = ConsolidationRecord(
            symbol=self.symbol, tf=self.tf,
            pair_index=pair_index, pair_label=pair_label,
            range_low=round(range_low, 5),
            range_high=round(range_high, 5),
            range_pips=round(range_pips, 2),
            low_swing_index=pair.low_node.index,
            low_swing_unix=pair.low_node.unix_time,
            low_swing_price=round(pair.low_node.price, 5),
            high_swing_index=pair.high_node.index,
            high_swing_unix=pair.high_node.unix_time,
            high_swing_price=round(pair.high_node.price, 5),
            anchor_index=pair.anchor_index,
            anchor_unix=pair.anchor_unix,
            start_index=bar.index, start_unix=bar.unix_time,
            state="candidate",
            last_price=round(bar.close, 5),
            position=round(position, 3), zone=zone,
        )

        self._active = record
        self._state = "CANDIDATE"

        return ConsolidationEvent(
            kind="started", record=record,
            at_index=bar.index, at_unix=bar.unix_time,
        )

    # ══════════════════════════════════════════════════════════
    # CANDIDATE: wait for formation or failure
    # ══════════════════════════════════════════════════════════
    def _advance_candidate(self, bar: Candle) -> Optional[ConsolidationEvent]:
        record = self._active
        assert record is not None

        if not _is_after_anchor(bar, record):
            return None

        updated = self._update_record_for_bar(record, bar)

        if updated.candles_outside_run >= self.exit_hold_bars:
            failed = replace(
                updated, state="failed", fail_reason="early_exit",
                exit_index=bar.index, exit_unix=bar.unix_time,
                exit_price=round(bar.close, 5),
                exit_direction=_exit_direction(updated.outside_run_side),
            )
            self._finish_active_pair()
            return ConsolidationEvent(
                kind="failed", record=failed,
                at_index=bar.index, at_unix=bar.unix_time,
            )

        if updated.candles_inside >= self.min_candles_inside:
            formed = replace(updated, state="confirmed")
            self._active = formed
            self._state = "CONFIRMED"
            return ConsolidationEvent(
                kind="formed", record=formed,
                at_index=bar.index, at_unix=bar.unix_time,
            )

        if updated.bars_since_start >= self.max_candidate_bars:
            failed = replace(
                updated, state="failed", fail_reason="stagnated",
                exit_index=bar.index, exit_unix=bar.unix_time,
                exit_price=round(bar.close, 5),
            )
            self._finish_active_pair()
            return ConsolidationEvent(
                kind="failed", record=failed,
                at_index=bar.index, at_unix=bar.unix_time,
            )

        self._active = updated
        return None

    # ══════════════════════════════════════════════════════════
    # CONFIRMED: wait for exit
    # ══════════════════════════════════════════════════════════
    def _advance_confirmed(self, bar: Candle) -> Optional[ConsolidationEvent]:
        record = self._active
        assert record is not None

        if not _is_after_anchor(bar, record):
            return None

        updated = self._update_record_for_bar(record, bar)

        if updated.candles_outside_run >= self.exit_hold_bars:
            exited = replace(
                updated, state="exited",
                exit_index=bar.index, exit_unix=bar.unix_time,
                exit_price=round(bar.close, 5),
                exit_direction=_exit_direction(updated.outside_run_side),
            )
            self._finish_active_pair()
            return ConsolidationEvent(
                kind="exited", record=exited,
                at_index=bar.index, at_unix=bar.unix_time,
            )

        self._active = updated
        return None

    # ══════════════════════════════════════════════════════════
    # Shared candle processing
    # ══════════════════════════════════════════════════════════
    def _update_record_for_bar(
        self, record: ConsolidationRecord, bar: Candle,
    ) -> ConsolidationRecord:
        body_low = min(bar.open, bar.close)
        body_high = max(bar.open, bar.close)

        body_inside = (
            record.range_low <= body_low
            and body_high <= record.range_high
        )
        close_inside = record.range_low <= bar.close <= record.range_high

        wick_above = bar.high > record.range_high
        wick_below = bar.low < record.range_low
        wick_out = body_inside and (wick_above or wick_below)

        position, zone = _zone(bar.close, record.range_low, record.range_high)

        if close_inside:
            close_side: Optional[str] = None
            outside_run = 0
            outside_run_side = None
        else:
            close_side = "above" if bar.close > record.range_high else "below"
            if record.outside_run_side == close_side:
                outside_run = record.candles_outside_run + 1
            else:
                outside_run = 1
            outside_run_side = close_side

        wick_events = record.wick_events
        if wick_out:
            wick_side = ("both" if wick_above and wick_below
                         else "above" if wick_above else "below")
            overshoot_above = max(0.0, bar.high - record.range_high) / self.pip_size
            overshoot_below = max(0.0, record.range_low - bar.low) / self.pip_size
            wick_events = record.wick_events + (
                WickEvent(
                    index=bar.index, unix=bar.unix_time,
                    side=wick_side,
                    bar_high=round(bar.high, 5), bar_low=round(bar.low, 5),
                    overshoot_above=round(overshoot_above, 2),
                    overshoot_below=round(overshoot_below, 2),
                ),
            )

        close_events = record.close_events
        if close_side is not None:
            overshoot = (
                (bar.close - record.range_high) if close_side == "above"
                else (record.range_low - bar.close)
            ) / self.pip_size
            close_events = record.close_events + (
                CloseEvent(
                    index=bar.index, unix=bar.unix_time,
                    close=round(bar.close, 5),
                    side=close_side,
                    overshoot=round(overshoot, 2),
                    run_count=outside_run,
                ),
            )

        is_equilibrium_touch = body_inside and zone == "equilibrium"

        return replace(
            record,
            candles_inside=record.candles_inside + (1 if body_inside else 0),
            wick_out_count=record.wick_out_count + (1 if wick_out else 0),
            candles_outside_run=outside_run,
            outside_run_side=outside_run_side,
            equilibrium_touches=(
                record.equilibrium_touches + 1
                if is_equilibrium_touch else record.equilibrium_touches
            ),
            bars_since_start=record.bars_since_start + 1,
            last_price=round(bar.close, 5),
            position=round(position, 3),
            zone=zone,
            wick_events=wick_events,
            close_events=close_events,
        )

    def _finish_active_pair(self) -> None:
        self._active = None
        self._state = "IDLE"
        self._cursor += 1


# ═══════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════

def _is_after_anchor(bar: Candle, record: ConsolidationRecord) -> bool:
    return (
        bar.index > record.anchor_index
        and bar.unix_time > record.anchor_unix
    )


def _pair_label(pair_index: int) -> str:
    if 0 <= pair_index < 25:
        return (f"{chr(ord('a') + pair_index)}-"
                f"{chr(ord('a') + pair_index + 1)}")
    return f"pair_{pair_index}"


def _exit_direction(outside_run_side: Optional[str]) -> Optional[str]:
    if outside_run_side == "above":
        return "up"
    if outside_run_side == "below":
        return "down"
    return None


def _zone(price: float, low: float, high: float) -> tuple[float, str]:
    span = high - low
    if span <= 0:
        return 0.5, "equilibrium"
    position = (price - low) / span
    if position < 0.4:
        return position, "discount"
    if position > 0.6:
        return position, "premium"
    return position, "equilibrium"


def make_tracker(
    symbol: str,
    tf: str,
    *,
    pip_size: float = 1.0,
    max_range_pips: float = DEFAULT_MAX_RANGE_PIPS,
) -> ConsolidationTracker:
    return ConsolidationTracker(
        symbol=symbol, tf=tf,
        pip_size=pip_size, max_range_pips=max_range_pips,
    )


__all__ = [
    "ConsolidationTracker",
    "DEFAULT_EXIT_HOLD_BARS",
    "DEFAULT_MAX_CANDIDATE_BARS",
    "DEFAULT_MAX_RANGE_PIPS",
    "DEFAULT_MIN_CANDLES_INSIDE",
    "make_tracker",
]