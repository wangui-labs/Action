# src/logic/consolidation.py
"""
Consolidation — forward-looking range tracker.

Uses the ordered SwingPair objects already created by the fractal pipeline:

    analyze_full(bars)
        → result.compressed   # clean alternating swings
        → result.pairs        # adjacent SwingPair objects

Consolidation does not create another swing-pair system. It uses the exact
pairs provided by fractals.

TIME-SAFE RULE
──────────────
The tracker processes one closed candle at a time. At time t, it receives
only pairs and candles already known at time t. It never inspects future
candles.

PAIR IDENTITY
─────────────
A pair list position such as pair_index=2 is temporary. It can change after
the rolling Window slides and older swings leave the pair list.

The stable identity is supplied by SwingPair:

    pair.pair_id

Example:

    XAUUSDm:15m:262-263

Meaning:

    start swing candle index = 262
    end swing candle index   = 263

The tracker uses pair.anchor_index as its forward-moving pair watermark.
This lets the Window slide without making the tracker forget which pairs it
already checked.

RULES
─────
1. Pairs are checked in chronological order.

2. A pair whose range is wider than max_range_pips is rejected before
   candle-level consolidation calculations begin.

3. Candle counting starts on the first candle after the pair anchor.

4. A body-inside candle satisfies:

       range_low <= min(open, close)
       max(open, close) <= range_high

5. A candidate becomes a confirmed consolidation after
   min_candles_inside body-inside candles. Default: 8.

6. A wick outside the box does not break the range when the candle body
   remains inside. Wick-outs are recorded separately.

7. A breakout requires exit_hold_bars consecutive closes outside the same
   side of the range. Default: 2.

8. A candidate must receive at least min_bars_before_early_exit candles
   before it can fail early. Default: 3.

   This prevents:

       pair accepted
       → two immediate outside candles
       → failed before the candidate had a reasonable chance to develop

9. Only one pair/range is active at a time. Newer pairs wait until the
   active pair forms and exits, or fails.

EVENT KINDS
───────────
pair_checked
    The actual SwingPair was screened.

    accepted
    width_reject
    invalid_range

started
    An accepted pair became a consolidation candidate.

formed
    The candidate reached min_candles_inside.

failed
    Candidate failed before formation:

    early_exit
    stagnated

exited
    Confirmed consolidation broke out after same-side outside closes.
"""
from __future__ import annotations

import logging
from dataclasses import replace
from typing import Optional, Sequence

from src.data_structures.structures import (
    Candle,
    CandleSnapshot,
    CloseEvent,
    ConsolidationEvent,
    ConsolidationRecord,
    SwingPair,
    WickEvent,
)


log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════
# Configuration defaults
# ═══════════════════════════════════════════════════════════════════

DEFAULT_MAX_RANGE_PIPS = 60.0
DEFAULT_MIN_CANDLES_INSIDE = 8
DEFAULT_EXIT_HOLD_BARS = 2
DEFAULT_MAX_CANDIDATE_BARS = 30

# Candidate must receive at least this many post-anchor candles before
# early_exit is allowed. This gives the range a fair chance to develop.
DEFAULT_MIN_BARS_BEFORE_EARLY_EXIT = 3


# ═══════════════════════════════════════════════════════════════════
# Consolidation tracker
# ═══════════════════════════════════════════════════════════════════

class ConsolidationTracker:
    """
    Forward-moving consolidation tracker for one symbol/timeframe.

    Input:

        tracker.on_bar(
            bar=current_closed_bar,
            pairs=current_fractal_pairs,
        )

    Optional debug input:

        tracker.on_bar(
            bar=current_closed_bar,
            pairs=current_fractal_pairs,
            candles=current_window_bars,
        )

    When `candles` is supplied, the tracker captures durable OHLC snapshots
    of the pair's start/end swing candles for event and record debugging.

    State:
        IDLE
            No active range. Check the next unhandled pair.

        CANDIDATE
            Count inside candles; may form, fail early, or stagnate.

        CONFIRMED
            Range formed. Watch for same-side confirmed exit.
    """

    def __init__(
        self,
        *,
        symbol: str,
        tf: str,
        pip_size: float = 1.0,
        max_range_pips: float = DEFAULT_MAX_RANGE_PIPS,
        min_candles_inside: int = DEFAULT_MIN_CANDLES_INSIDE,
        exit_hold_bars: int = DEFAULT_EXIT_HOLD_BARS,
        max_candidate_bars: int = DEFAULT_MAX_CANDIDATE_BARS,
        min_bars_before_early_exit: int = (
            DEFAULT_MIN_BARS_BEFORE_EARLY_EXIT
        ),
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

        if min_bars_before_early_exit <= 0:
            raise ValueError(
                "min_bars_before_early_exit must be greater than zero"
            )

        self.symbol = symbol
        self.tf = tf
        self.pip_size = pip_size
        self.max_range_pips = max_range_pips
        self.min_candles_inside = min_candles_inside
        self.exit_hold_bars = exit_hold_bars
        self.max_candidate_bars = max_candidate_bars
        self.min_bars_before_early_exit = min_bars_before_early_exit

        self._state: str = "IDLE"
        self._active: Optional[ConsolidationRecord] = None

        # Stable forward watermark.
        #
        # This is not a temporary index into the current `pairs` list.
        # It records the anchor index of the most recent pair that was:
        #
        #   - width rejected;
        #   - rejected as invalid;
        #   - failed;
        #   - exited.
        #
        # Pair anchor indexes move forward in an ordered swing sequence.
        self._last_handled_anchor_index: int = -1
        self._last_handled_anchor_unix: int = 0

        # Kept as a simple count for compatibility/debugging. It is not the
        # same as a current list position after the rolling Window slides.
        self._handled_pair_count: int = 0

    # ── Read-only state ─────────────────────────────────────────
    @property
    def active_range(self) -> Optional[ConsolidationRecord]:
        """Current candidate/confirmed range, or None while idle."""
        return self._active

    @property
    def is_ranging(self) -> bool:
        """True only when the active candidate has formed."""
        return self._state == "CONFIRMED" and self._active is not None

    @property
    def state(self) -> str:
        """IDLE | CANDIDATE | CONFIRMED."""
        return self._state

    @property
    def cursor(self) -> int:
        """
        Compatibility/debug counter.

        This is the number of pairs fully handled by this tracker. It is
        not used to index into the current pairs list.
        """
        return self._handled_pair_count

    @property
    def last_handled_anchor_index(self) -> int:
        """Stable forward watermark for pair traversal."""
        return self._last_handled_anchor_index

    # ══════════════════════════════════════════════════════════
    # Public interface
    # ══════════════════════════════════════════════════════════
    def on_bar(
        self,
        bar: Candle,
        pairs: Sequence[SwingPair],
        *,
        candles: Sequence[Candle] = (),
    ) -> list[ConsolidationEvent]:
        """
        Process one newly closed candle.

        `pairs` must be the current ordered list from the fractal pipeline.

        `candles` is optional. When provided, it lets the tracker capture
        start/end OHLC snapshots for the exact source candles that formed
        the SwingPair.

        Returns only events that happened on this candle.
        """
        if bar.symbol != self.symbol or bar.timeframe != self.tf:
            raise ValueError(
                "ConsolidationTracker received mismatched bar: "
                f"tracker={self.symbol}/{self.tf} "
                f"bar={bar.symbol}/{bar.timeframe}"
            )

        if self._state == "IDLE":
            return self._try_start_next_pair(
                bar=bar,
                pairs=pairs,
                candles=candles,
            )

        if self._state == "CANDIDATE":
            event = self._advance_candidate(bar)
            return [event] if event is not None else []

        if self._state == "CONFIRMED":
            event = self._advance_confirmed(bar)
            return [event] if event is not None else []

        log.warning(
            "Unknown consolidation state: symbol=%s tf=%s state=%s",
            self.symbol,
            self.tf,
            self._state,
        )
        return []

    # ══════════════════════════════════════════════════════════
    # IDLE: find next real unhandled pair
    # ══════════════════════════════════════════════════════════
    def _try_start_next_pair(
        self,
        *,
        bar: Candle,
        pairs: Sequence[SwingPair],
        candles: Sequence[Candle],
    ) -> list[ConsolidationEvent]:
        """
        Find and screen the next ordered pair after the stable watermark.

        The list position can change as a rolling Window slides, so this
        method never uses a previous list position as the persistent cursor.

        Instead, it considers only pairs whose anchor is later than the
        most recently handled anchor.
        """
        events: list[ConsolidationEvent] = []
        candle_by_index = {
            candle.index: candle
            for candle in candles
        }

        for pair_position, pair in enumerate(pairs):
            # Skip pairs already handled in an earlier call.
            if pair.anchor_index <= self._last_handled_anchor_index:
                continue

            # Pairs are ordered by time. If this pair's anchor has not yet
            # passed, later pairs cannot be eligible either.
            if (
                bar.index <= pair.anchor_index
                or bar.unix_time <= pair.anchor_unix
            ):
                break

            start_snapshot = _snapshot_for(
                candle_by_index,
                pair.start.index,
            )
            end_snapshot = _snapshot_for(
                candle_by_index,
                pair.end.index,
            )

            range_low = pair.range_low
            range_high = pair.range_high
            range_price = pair.range_width
            range_pips = range_price / self.pip_size
            pair_label = _pair_label(pair, pair_position)

            # ── Reject invalid range data ─────────────────────
            if range_price <= 0:
                events.append(
                    self._pair_checked_event(
                        bar=bar,
                        pair=pair,
                        pair_position=pair_position,
                        pair_label=pair_label,
                        range_pips=range_pips,
                        start_snapshot=start_snapshot,
                        end_snapshot=end_snapshot,
                        check_result="invalid_range",
                        reason="range_high_not_above_range_low",
                    )
                )

                self._mark_pair_handled(pair)
                continue

            # ── Reject over-wide pair before candle calculations ──
            if range_pips > self.max_range_pips:
                events.append(
                    self._pair_checked_event(
                        bar=bar,
                        pair=pair,
                        pair_position=pair_position,
                        pair_label=pair_label,
                        range_pips=range_pips,
                        start_snapshot=start_snapshot,
                        end_snapshot=end_snapshot,
                        check_result="width_reject",
                        reason="range_exceeds_maximum",
                    )
                )

                self._mark_pair_handled(pair)
                continue

            # ── Accepted: create candidate ────────────────────
            events.append(
                self._pair_checked_event(
                    bar=bar,
                    pair=pair,
                    pair_position=pair_position,
                    pair_label=pair_label,
                    range_pips=range_pips,
                    start_snapshot=start_snapshot,
                    end_snapshot=end_snapshot,
                    check_result="accepted",
                    reason=None,
                )
            )

            started_event = self._start_candidate(
                pair=pair,
                pair_position=pair_position,
                pair_label=pair_label,
                bar=bar,
                start_snapshot=start_snapshot,
                end_snapshot=end_snapshot,
            )
            events.append(started_event)

            # The current bar is already after the anchor. Count it now.
            #
            # This makes the first normal candle after the pair anchor the
            # first candidate candle, matching the written specification.
            first_update = self._advance_candidate(bar)

            if first_update is not None:
                events.append(first_update)

            # Only one active pair can exist at a time. Even if the candidate
            # failed on this first candle, wait until the next candle before
            # checking another pair.
            return events

        return events

    def _pair_checked_event(
        self,
        *,
        bar: Candle,
        pair: SwingPair,
        pair_position: int,
        pair_label: str,
        range_pips: float,
        start_snapshot: Optional[CandleSnapshot],
        end_snapshot: Optional[CandleSnapshot],
        check_result: str,
        reason: Optional[str],
    ) -> ConsolidationEvent:
        """Build a pair_checked event using exact SwingPair identity."""
        return ConsolidationEvent(
            kind="pair_checked",
            at_index=bar.index,
            at_unix=bar.unix_time,

            # Temporary current position; useful only for traversal debug.
            pair_index=pair_position,
            pair_label=pair_label,

            # Stable actual source-pair identity.
            pair_id=pair.pair_id,
            pair_order=pair.pair_order,

            pair_start_index=pair.start.index,
            pair_start_unix=pair.start.unix_time,
            pair_start_price=round(pair.start.price, 5),
            pair_start_type=pair.start.swing_type,

            pair_end_index=pair.end.index,
            pair_end_unix=pair.end.unix_time,
            pair_end_price=round(pair.end.price, 5),
            pair_end_type=pair.end.swing_type,

            pair_start_candle=start_snapshot,
            pair_end_candle=end_snapshot,

            range_low=round(pair.range_low, 5),
            range_high=round(pair.range_high, 5),
            range_pips=round(range_pips, 2),

            anchor_index=pair.anchor_index,
            anchor_unix=pair.anchor_unix,

            check_result=check_result,
            reason=reason,
        )

    def _start_candidate(
        self,
        *,
        pair: SwingPair,
        pair_position: int,
        pair_label: str,
        bar: Candle,
        start_snapshot: Optional[CandleSnapshot],
        end_snapshot: Optional[CandleSnapshot],
    ) -> ConsolidationEvent:
        """
        Create an active candidate record.

        The candidate begins on this bar because the caller has already
        verified that bar is strictly after pair.anchor_index/anchor_unix.
        """
        range_low = pair.range_low
        range_high = pair.range_high
        range_pips = pair.range_width / self.pip_size
        position, zone = _zone(bar.close, range_low, range_high)

        record = ConsolidationRecord(
            symbol=self.symbol,
            tf=self.tf,

            # Existing list-position/debug fields.
            pair_index=pair_position,
            pair_label=pair_label,

            # Range.
            range_low=round(range_low, 5),
            range_high=round(range_high, 5),
            range_pips=round(range_pips, 2),

            # Normalized high/low source swings.
            low_swing_index=pair.low_node.index,
            low_swing_unix=pair.low_node.unix_time,
            low_swing_price=round(pair.low_node.price, 5),

            high_swing_index=pair.high_node.index,
            high_swing_unix=pair.high_node.unix_time,
            high_swing_price=round(pair.high_node.price, 5),

            # Pair anchor.
            anchor_index=pair.anchor_index,
            anchor_unix=pair.anchor_unix,

            # Current bar is the first post-anchor candidate bar.
            start_index=bar.index,
            start_unix=bar.unix_time,

            # Stable pair identity/details.
            pair_id=pair.pair_id,
            pair_order=pair.pair_order,

            pair_start_index=pair.start.index,
            pair_start_unix=pair.start.unix_time,
            pair_start_price=round(pair.start.price, 5),
            pair_start_type=pair.start.swing_type,

            pair_end_index=pair.end.index,
            pair_end_unix=pair.end.unix_time,
            pair_end_price=round(pair.end.price, 5),
            pair_end_type=pair.end.swing_type,

            pair_start_candle=start_snapshot,
            pair_end_candle=end_snapshot,

            state="candidate",
            last_price=round(bar.close, 5),
            position=round(position, 3),
            zone=zone,
        )

        self._active = record
        self._state = "CANDIDATE"

        return ConsolidationEvent(
            kind="started",
            record=record,
            at_index=bar.index,
            at_unix=bar.unix_time,
        )

    # ══════════════════════════════════════════════════════════
    # CANDIDATE: wait for formation or failure
    # ══════════════════════════════════════════════════════════
    def _advance_candidate(
        self,
        bar: Candle,
    ) -> Optional[ConsolidationEvent]:
        record = self._active
        assert record is not None

        # Safety guard: anchor candle and older candles never count.
        if not _is_after_anchor(bar, record):
            return None

        updated = self._update_record_for_bar(record, bar)

        # Early exit requires:
        #
        # 1. required same-side outside close run; and
        # 2. at least three post-anchor candidate candles by default.
        #
        # This prevents a strong trend from killing every pair immediately
        # after two candles without allowing a reasonable observation period.
        if (
            updated.candles_outside_run >= self.exit_hold_bars
            and updated.bars_since_start >= self.min_bars_before_early_exit
        ):
            failed = replace(
                updated,
                state="failed",
                fail_reason="early_exit",
                exit_index=bar.index,
                exit_unix=bar.unix_time,
                exit_price=round(bar.close, 5),
                exit_direction=_exit_direction(updated.outside_run_side),
            )

            self._finish_active_pair(failed)

            return ConsolidationEvent(
                kind="failed",
                record=failed,
                at_index=bar.index,
                at_unix=bar.unix_time,
            )

        # Formation wins if this candle also reaches max_candidate_bars.
        if updated.candles_inside >= self.min_candles_inside:
            formed = replace(updated, state="confirmed")

            self._active = formed
            self._state = "CONFIRMED"

            return ConsolidationEvent(
                kind="formed",
                record=formed,
                at_index=bar.index,
                at_unix=bar.unix_time,
            )

        # Candidate did not gain enough inside candles in time.
        if updated.bars_since_start >= self.max_candidate_bars:
            failed = replace(
                updated,
                state="failed",
                fail_reason="stagnated",
                exit_index=bar.index,
                exit_unix=bar.unix_time,
                exit_price=round(bar.close, 5),
            )

            self._finish_active_pair(failed)

            return ConsolidationEvent(
                kind="failed",
                record=failed,
                at_index=bar.index,
                at_unix=bar.unix_time,
            )

        self._active = updated
        return None

    # ══════════════════════════════════════════════════════════
    # CONFIRMED: wait for exit
    # ══════════════════════════════════════════════════════════
    def _advance_confirmed(
        self,
        bar: Candle,
    ) -> Optional[ConsolidationEvent]:
        record = self._active
        assert record is not None

        if not _is_after_anchor(bar, record):
            return None

        updated = self._update_record_for_bar(record, bar)

        if updated.candles_outside_run >= self.exit_hold_bars:
            exited = replace(
                updated,
                state="exited",
                exit_index=bar.index,
                exit_unix=bar.unix_time,
                exit_price=round(bar.close, 5),
                exit_direction=_exit_direction(updated.outside_run_side),
            )

            self._finish_active_pair(exited)

            return ConsolidationEvent(
                kind="exited",
                record=exited,
                at_index=bar.index,
                at_unix=bar.unix_time,
            )

        self._active = updated
        return None

    # ══════════════════════════════════════════════════════════
    # Shared active-range candle processing
    # ══════════════════════════════════════════════════════════
    def _update_record_for_bar(
        self,
        record: ConsolidationRecord,
        bar: Candle,
    ) -> ConsolidationRecord:
        """
        Evaluate one closed candle against the active consolidation box.

        Updates:
            - inside-body count;
            - wick-out history;
            - same-side outside-close run;
            - equilibrium-touch count;
            - current price position/zone.
        """
        body_low = min(bar.open, bar.close)
        body_high = max(bar.open, bar.close)

        body_inside = (
            record.range_low <= body_low
            and body_high <= record.range_high
        )

        close_inside = (
            record.range_low <= bar.close <= record.range_high
        )

        wick_above = bar.high > record.range_high
        wick_below = bar.low < record.range_low

        # Wicks matter only when the candle body remained inside.
        wick_out = body_inside and (wick_above or wick_below)

        position, zone = _zone(
            price=bar.close,
            low=record.range_low,
            high=record.range_high,
        )

        # ── Same-side outside-close run ───────────────────────
        #
        # Example range: 0 to 100
        #
        # close 105, then 112:
        #     above run = 2 → confirmed upward break.
        #
        # close 105, then -5:
        #     side changed above → below;
        #     reset run to 1, not 2.
        if close_inside:
            close_side: Optional[str] = None
            outside_run = 0
            outside_run_side = None
        else:
            close_side = (
                "above"
                if bar.close > record.range_high
                else "below"
            )

            if record.outside_run_side == close_side:
                outside_run = record.candles_outside_run + 1
            else:
                outside_run = 1

            outside_run_side = close_side

        # ── Wick event ───────────────────────────────────────
        wick_events = record.wick_events

        if wick_out:
            wick_side = (
                "both"
                if wick_above and wick_below
                else "above"
                if wick_above
                else "below"
            )

            overshoot_above = (
                max(0.0, bar.high - record.range_high)
                / self.pip_size
            )

            overshoot_below = (
                max(0.0, record.range_low - bar.low)
                / self.pip_size
            )

            wick_events = record.wick_events + (
                WickEvent(
                    index=bar.index,
                    unix=bar.unix_time,
                    side=wick_side,
                    bar_high=round(bar.high, 5),
                    bar_low=round(bar.low, 5),
                    overshoot_above=round(overshoot_above, 2),
                    overshoot_below=round(overshoot_below, 2),
                ),
            )

        # ── Outside-close event ───────────────────────────────
        close_events = record.close_events

        if close_side is not None:
            overshoot = (
                (bar.close - record.range_high)
                if close_side == "above"
                else (record.range_low - bar.close)
            ) / self.pip_size

            close_events = record.close_events + (
                CloseEvent(
                    index=bar.index,
                    unix=bar.unix_time,
                    close=round(bar.close, 5),
                    side=close_side,
                    overshoot=round(overshoot, 2),
                    run_count=outside_run,
                ),
            )

        # A touch means:
        #
        #   - the full candle body was inside the range; and
        #   - the closing price was in the equilibrium zone.
        #
        # For a 0–100 box, equilibrium is 40–60.
        equilibrium_touch = (
            body_inside
            and zone == "equilibrium"
        )

        return replace(
            record,

            candles_inside=(
                record.candles_inside + 1
                if body_inside
                else record.candles_inside
            ),

            wick_out_count=(
                record.wick_out_count + 1
                if wick_out
                else record.wick_out_count
            ),

            candles_outside_run=outside_run,
            outside_run_side=outside_run_side,

            equilibrium_touches=(
                record.equilibrium_touches + 1
                if equilibrium_touch
                else record.equilibrium_touches
            ),

            bars_since_start=record.bars_since_start + 1,

            last_price=round(bar.close, 5),
            position=round(position, 3),
            zone=zone,

            wick_events=wick_events,
            close_events=close_events,
        )

    # ══════════════════════════════════════════════════════════
    # Pair completion / forward watermark
    # ══════════════════════════════════════════════════════════
    def _mark_pair_handled(self, pair: SwingPair) -> None:
        """
        Advance the stable pair watermark after a pair is rejected.

        This uses real anchor identity, not current pair-list position.
        """
        self._last_handled_anchor_index = max(
            self._last_handled_anchor_index,
            pair.anchor_index,
        )

        self._last_handled_anchor_unix = max(
            self._last_handled_anchor_unix,
            pair.anchor_unix,
        )

        self._handled_pair_count += 1

    def _finish_active_pair(
        self,
        record: ConsolidationRecord,
    ) -> None:
        """
        End active candidate/confirmed range and move forward.

        The next pair is not evaluated on this same candle. It waits for
        the next closed candle. This keeps terminal events clear and avoids
        one candle being used to end one range and start another.
        """
        self._last_handled_anchor_index = max(
            self._last_handled_anchor_index,
            record.anchor_index,
        )

        self._last_handled_anchor_unix = max(
            self._last_handled_anchor_unix,
            record.anchor_unix,
        )

        self._handled_pair_count += 1
        self._active = None
        self._state = "IDLE"


# ═══════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════

def _snapshot_for(
    candle_by_index: dict[int, Candle],
    index: int,
) -> Optional[CandleSnapshot]:
    """
    Return a durable OHLC snapshot for a source swing candle, if the caller
    supplied that candle in `on_bar(..., candles=...)`.

    Snapshot absence does not affect consolidation logic. It only means full
    source-candle OHLC details are unavailable in logs.
    """
    candle = candle_by_index.get(index)

    if candle is None:
        return None

    return CandleSnapshot.from_candle(candle)


def _is_after_anchor(
    bar: Candle,
    record: ConsolidationRecord,
) -> bool:
    """
    A candle can be evaluated only after the pair's anchor swing.

    Both index and Unix time are checked for clarity and data safety.
    """
    return (
        bar.index > record.anchor_index
        and bar.unix_time > record.anchor_unix
    )


def _pair_label(
    pair: SwingPair,
    pair_position: int,
) -> str:
    """
    Readable traversal label.

    This is not the permanent identity. `pair.pair_id` is the permanent
    identity. The list position is included only to show where the pair was
    located in the current pairs list at screening time.

    Example:
        pair#2 (swing_high@262→swing_low@263)
    """
    return (
        f"pair#{pair_position} "
        f"({pair.start.swing_type}@{pair.start.index}"
        f"→{pair.end.swing_type}@{pair.end.index})"
    )


def _exit_direction(
    outside_run_side: Optional[str],
) -> Optional[str]:
    """Convert range-side wording into market direction wording."""
    if outside_run_side == "above":
        return "up"

    if outside_run_side == "below":
        return "down"

    return None


def _zone(
    price: float,
    low: float,
    high: float,
) -> tuple[float, str]:
    """
    Return relative price position and range zone.

    For a 0–100 range:

        position < 0.0:
            below the box

        0.0–0.4:
            discount

        0.4–0.6:
            equilibrium

        0.6–1.0:
            premium

        position > 1.0:
            above the box
    """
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
    min_candles_inside: int = DEFAULT_MIN_CANDLES_INSIDE,
    exit_hold_bars: int = DEFAULT_EXIT_HOLD_BARS,
    max_candidate_bars: int = DEFAULT_MAX_CANDIDATE_BARS,
    min_bars_before_early_exit: int = (
        DEFAULT_MIN_BARS_BEFORE_EARLY_EXIT
    ),
) -> ConsolidationTracker:
    """Construct one configured ConsolidationTracker."""
    return ConsolidationTracker(
        symbol=symbol,
        tf=tf,
        pip_size=pip_size,
        max_range_pips=max_range_pips,
        min_candles_inside=min_candles_inside,
        exit_hold_bars=exit_hold_bars,
        max_candidate_bars=max_candidate_bars,
        min_bars_before_early_exit=min_bars_before_early_exit,
    )


__all__ = [
    "ConsolidationTracker",
    "DEFAULT_EXIT_HOLD_BARS",
    "DEFAULT_MAX_CANDIDATE_BARS",
    "DEFAULT_MAX_RANGE_PIPS",
    "DEFAULT_MIN_BARS_BEFORE_EARLY_EXIT",
    "DEFAULT_MIN_CANDLES_INSIDE",
    "make_tracker",
]
