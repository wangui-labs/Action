# src/logic/consolidation.py
"""
Consolidation — forward-looking range tracker.

Uses SwingPair objects from fractals.py. SwingPair must provide:

    pair.low_node
    pair.high_node
    pair.range_low
    pair.range_high
    pair.range_width
    pair.anchor_node
    pair.anchor_index
    pair.anchor_unix

RULES
─────
1. Swing pairs are checked in their existing order:

       a-b → b-c → c-d → d-e → ...

2. A pair is rejected before candle analysis when its range is larger
   than `max_range_pips`.

       Example:
           low = 80
           high = 100
           range = 20 pips
           maximum = 60 pips

           20 <= 60 → accepted and watched.
           80 > 60  → width_reject; do not watch candles.

3. After a pair is accepted, counting begins only after its anchor:

       bar.index > pair.anchor_index
       bar.unix_time > pair.anchor_unix

4. A candle is inside when its full body is inside the range:

       range_low <= min(open, close)
       max(open, close) <= range_high

5. The range forms after `min_candles_inside` inside candles.
   Default: 8.

6. A wick outside does not break the range if the candle body remains
   inside. Wicks are recorded as side events.

7. A breakout requires `exit_hold_bars` consecutive closes outside
   the SAME side of the box. Default: 2.

8. Only one range is active at a time. Newer swing pairs wait while
   the active pair is being evaluated. When it fails or exits, the
   cursor advances by one. The next pair begins on the next bar.

EVENT KINDS
───────────
pair_checked
    A completed swing pair was screened:
        accepted
        width_reject
        invalid_range

started
    An accepted pair became a candidate.

formed
    Candidate reached the required number of inside candles.

failed
    Candidate did not form:
        early_exit
        stagnated

exited
    Confirmed consolidation closed outside on the same side for the
    required number of consecutive candles.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import Optional, Sequence

from src.data_structures import Candle
from src.logic.fractals import SwingPair


log = logging.getLogger(__name__)


# ── Configuration defaults ─────────────────────────────────────────
DEFAULT_MAX_RANGE_PIPS = 60.0
DEFAULT_MIN_CANDLES_INSIDE = 8
DEFAULT_EXIT_HOLD_BARS = 2
DEFAULT_MAX_CANDIDATE_BARS = 30


# ═══════════════════════════════════════════════════════════════════
# Side-event records
# ═══════════════════════════════════════════════════════════════════
@dataclass(frozen=True, slots=True)
class WickEvent:
    """A candle body stayed inside, but its wick crossed the range."""

    index: int
    unix: int
    side: str  # "above" | "below" | "both"
    bar_high: float
    bar_low: float
    overshoot_above: float
    overshoot_below: float


@dataclass(frozen=True, slots=True)
class CloseEvent:
    """A candle closed outside the range."""

    index: int
    unix: int
    close: float
    side: str  # "above" | "below"
    overshoot: float
    run_count: int


# ═══════════════════════════════════════════════════════════════════
# Active / terminal range record
# ═══════════════════════════════════════════════════════════════════
@dataclass(frozen=True, slots=True)
class ConsolidationRecord:
    """
    State and event history for one accepted SwingPair.

    `anchor_index` and `anchor_unix` come directly from the SwingPair.
    The first candle that can be counted must be after both values.
    """

    symbol: str
    tf: str

    # ── Pair identity ──────────────────────────────────────────
    pair_index: int
    pair_label: str

    # ── Range box ──────────────────────────────────────────────
    range_low: float
    range_high: float
    range_pips: float

    # ── Swings that created the range ───────────────────────────
    low_swing_index: int
    low_swing_unix: int
    low_swing_price: float
    high_swing_index: int
    high_swing_unix: int
    high_swing_price: float

    # ── Pair anchor: supplied by SwingPair ──────────────────────
    anchor_index: int
    anchor_unix: int

    # ── Candidate start: first bar after anchor that started it ─
    start_index: int
    start_unix: int

    # ── State ──────────────────────────────────────────────────
    state: str = "candidate"  # candidate | confirmed | failed | exited

    # ── Counts ─────────────────────────────────────────────────
    candles_inside: int = 0
    wick_out_count: int = 0
    candles_outside_run: int = 0
    outside_run_side: Optional[str] = None  # None | above | below
    equilibrium_touches: int = 0
    bars_since_start: int = 0

    # ── Current location ───────────────────────────────────────
    last_price: float = 0.0
    position: float = 0.5
    zone: str = "equilibrium"

    # ── Detailed event history ─────────────────────────────────
    wick_events: tuple[WickEvent, ...] = ()
    close_events: tuple[CloseEvent, ...] = ()

    # ── Terminal result ─────────────────────────────────────────
    exit_index: Optional[int] = None
    exit_unix: Optional[int] = None
    exit_price: Optional[float] = None
    exit_direction: Optional[str] = None  # up | down
    fail_reason: Optional[str] = None  # early_exit | stagnated

    @property
    def is_active(self) -> bool:
        return self.state in ("candidate", "confirmed")

    @property
    def is_confirmed(self) -> bool:
        return self.state == "confirmed"

    @property
    def is_failed(self) -> bool:
        return self.state == "failed"

    @property
    def is_exited(self) -> bool:
        return self.state == "exited"

    def describe(self) -> str:
        """One-line range summary."""
        text = (
            f"{self.pair_label} "
            f"range=[{self.range_low:.2f}..{self.range_high:.2f}] "
            f"size={self.range_pips:.1f}p "
            f"state={self.state} "
            f"inside={self.candles_inside} "
            f"wicks={self.wick_out_count} "
            f"eq_touches={self.equilibrium_touches} "
            f"outside_run={self.candles_outside_run}"
        )

        if self.outside_run_side is not None:
            text += f"({self.outside_run_side})"

        if self.state == "failed":
            text += f" fail={self.fail_reason}"

        if self.state == "exited":
            text += (
                f" exit={self.exit_direction}"
                f"@{self.exit_price:.2f}"
                f"(unix={self.exit_unix})"
            )

        return text


# ═══════════════════════════════════════════════════════════════════
# Consolidation event
# ═══════════════════════════════════════════════════════════════════
@dataclass(frozen=True, slots=True)
class ConsolidationEvent:
    """
    Event emitted during swing screening or consolidation tracking.

    `record` is populated for:
        started, formed, failed, exited

    `record` is None for:
        pair_checked

    This allows rejected pairs to be logged without pretending they
    became active consolidation candidates.
    """

    kind: str  # pair_checked | started | formed | failed | exited
    at_index: int
    at_unix: int

    # Lifecycle event data.
    record: Optional[ConsolidationRecord] = None

    # Pair-screening event data.
    pair_index: int = -1
    pair_label: str = ""
    range_low: Optional[float] = None
    range_high: Optional[float] = None
    range_pips: Optional[float] = None
    anchor_index: Optional[int] = None
    anchor_unix: Optional[int] = None
    check_result: Optional[str] = None  # accepted | width_reject | invalid_range
    reason: Optional[str] = None

    def describe(self) -> str:
        if self.kind == "pair_checked":
            return (
                f"pair_checked {self.pair_label} "
                f"range=[{self.range_low:.2f}..{self.range_high:.2f}] "
                f"size={self.range_pips:.1f}p "
                f"anchor=(idx={self.anchor_index}, unix={self.anchor_unix}) "
                f"result={self.check_result}"
                + (f" reason={self.reason}" if self.reason else "")
            )

        if self.record is None:
            return f"{self.kind}: no record"

        return (
            f"{self.kind} "
            f"idx={self.at_index} unix={self.at_unix}: "
            f"{self.record.describe()}"
        )

    def to_log_row(self) -> dict:
        """
        Flat data for a DataFrame, CSV, or analysis/replay log.
        """
        record = self.record

        return {
            "event_kind": self.kind,
            "event_index": self.at_index,
            "event_unix": self.at_unix,

            "pair_index": record.pair_index if record else self.pair_index,
            "pair_label": record.pair_label if record else self.pair_label,

            "range_low": record.range_low if record else self.range_low,
            "range_high": record.range_high if record else self.range_high,
            "range_pips": record.range_pips if record else self.range_pips,

            "anchor_index": record.anchor_index if record else self.anchor_index,
            "anchor_unix": record.anchor_unix if record else self.anchor_unix,

            "pair_check_result": self.check_result,
            "event_reason": self.reason,

            "state": record.state if record else None,
            "start_index": record.start_index if record else None,
            "start_unix": record.start_unix if record else None,

            "candles_inside": record.candles_inside if record else 0,
            "wick_out_count": record.wick_out_count if record else 0,
            "equilibrium_touches": (
                record.equilibrium_touches if record else 0
            ),
            "outside_close_run": (
                record.candles_outside_run if record else 0
            ),
            "outside_run_side": (
                record.outside_run_side if record else None
            ),
            "bars_since_start": record.bars_since_start if record else 0,

            "exit_index": record.exit_index if record else None,
            "exit_unix": record.exit_unix if record else None,
            "exit_price": record.exit_price if record else None,
            "exit_direction": record.exit_direction if record else None,
            "fail_reason": record.fail_reason if record else None,
        }


# ═══════════════════════════════════════════════════════════════════
# Consolidation tracker
# ═══════════════════════════════════════════════════════════════════
class ConsolidationTracker:
    """
    Forward-looking consolidation tracker for one symbol/timeframe.

    Input:
        on_bar(closed_bar, ordered_swing_pairs)

    Important behavior:
        - Checks pairs in their existing order.
        - Allows only one active pair/range at a time.
        - Does not inspect later pairs while a range is active.
        - Uses pair.anchor_index and pair.anchor_unix before counting.
        - Begins next pair only on the bar after failure/exit.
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
        """True only when the active range has reached confirmed state."""
        return self._state == "CONFIRMED" and self._active is not None

    @property
    def state(self) -> str:
        return self._state

    @property
    def cursor(self) -> int:
        """The next ordered pair index to process."""
        return self._cursor

    # ══════════════════════════════════════════════════════════
    # Public: one closed candle in, events out
    # ══════════════════════════════════════════════════════════
    def on_bar(
        self,
        bar: Candle,
        pairs: Sequence[SwingPair],
    ) -> list[ConsolidationEvent]:
        """
        Process one closed candle.

        If the active range fails or exits on this candle, the tracker
        does not inspect the next pair until the next call / next bar.
        """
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
            self.symbol,
            self.tf,
            self._state,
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
        """
        Check pairs beginning at the current cursor.

        A pair cannot be screened until its anchor swing is in the past:

            bar.index > pair.anchor_index
            bar.unix_time > pair.anchor_unix

        A width-rejected pair emits pair_checked, advances the cursor,
        and receives no candle-level consolidation calculations.

        The first accepted pair emits:
            pair_checked
            started
        """
        events: list[ConsolidationEvent] = []
        pairs_list = list(pairs)

        while self._cursor < len(pairs_list):
            pair_index = self._cursor
            pair = pairs_list[pair_index]

            # Use the properties you added in SwingPair.
            anchor_index = pair.anchor_index
            anchor_unix = pair.anchor_unix

            # Wait until the bar after the confirmed swing pair anchor.
            # Do not reject or advance the cursor while waiting.
            if bar.index <= anchor_index or bar.unix_time <= anchor_unix:
                break

            range_low = pair.range_low
            range_high = pair.range_high
            range_price = pair.range_width
            range_pips = range_price / self.pip_size
            pair_label = _pair_label(pair_index)

            # A valid range must have a positive high-low distance.
            if range_price <= 0:
                events.append(
                    self._pair_checked_event(
                        bar=bar,
                        pair_index=pair_index,
                        pair_label=pair_label,
                        range_low=range_low,
                        range_high=range_high,
                        range_pips=range_pips,
                        anchor_index=anchor_index,
                        anchor_unix=anchor_unix,
                        check_result="invalid_range",
                        reason="range_high_not_above_range_low",
                    )
                )
                self._cursor += 1
                continue

            # Larger than the maximum allowed consolidation box.
            # This pair never becomes a candidate.
            if range_pips > self.max_range_pips:
                events.append(
                    self._pair_checked_event(
                        bar=bar,
                        pair_index=pair_index,
                        pair_label=pair_label,
                        range_low=range_low,
                        range_high=range_high,
                        range_pips=range_pips,
                        anchor_index=anchor_index,
                        anchor_unix=anchor_unix,
                        check_result="width_reject",
                        reason="range_exceeds_maximum",
                    )
                )
                self._cursor += 1
                continue

            # This pair is small enough to watch for consolidation.
            events.append(
                self._pair_checked_event(
                    bar=bar,
                    pair_index=pair_index,
                    pair_label=pair_label,
                    range_low=range_low,
                    range_high=range_high,
                    range_pips=range_pips,
                    anchor_index=anchor_index,
                    anchor_unix=anchor_unix,
                    check_result="accepted",
                    reason=None,
                )
            )

            events.append(
                self._start_candidate(
                    pair=pair,
                    pair_index=pair_index,
                    pair_label=pair_label,
                    bar=bar,
                )
            )
            break

        return events

    def _pair_checked_event(
        self,
        *,
        bar: Candle,
        pair_index: int,
        pair_label: str,
        range_low: float,
        range_high: float,
        range_pips: float,
        anchor_index: int,
        anchor_unix: int,
        check_result: str,
        reason: Optional[str],
    ) -> ConsolidationEvent:
        """Create one pair_checked event."""
        return ConsolidationEvent(
            kind="pair_checked",
            at_index=bar.index,
            at_unix=bar.unix_time,
            pair_index=pair_index,
            pair_label=pair_label,
            range_low=round(range_low, 5),
            range_high=round(range_high, 5),
            range_pips=round(range_pips, 2),
            anchor_index=anchor_index,
            anchor_unix=anchor_unix,
            check_result=check_result,
            reason=reason,
        )

    def _start_candidate(
        self,
        *,
        pair: SwingPair,
        pair_index: int,
        pair_label: str,
        bar: Candle,
    ) -> ConsolidationEvent:
        """
        Start watching one accepted range.

        The current bar is already after `pair.anchor_index` and
        `pair.anchor_unix`, but it is not counted here. Counting begins
        on the next call to `_advance_candidate`.
        """
        range_low = pair.range_low
        range_high = pair.range_high
        range_pips = pair.range_width / self.pip_size
        position, zone = _zone(bar.close, range_low, range_high)

        record = ConsolidationRecord(
            symbol=self.symbol,
            tf=self.tf,
            pair_index=pair_index,
            pair_label=pair_label,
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
            start_index=bar.index,
            start_unix=bar.unix_time,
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

        if not _is_after_anchor(bar, record):
            return None

        updated = self._update_record_for_bar(record, bar)

        # Price left the box twice on the same side before forming.
        if updated.candles_outside_run >= self.exit_hold_bars:
            failed = replace(
                updated,
                state="failed",
                fail_reason="early_exit",
                exit_index=bar.index,
                exit_unix=bar.unix_time,
                exit_price=round(bar.close, 5),
                exit_direction=_exit_direction(updated.outside_run_side),
            )
            self._finish_active_pair()

            return ConsolidationEvent(
                kind="failed",
                record=failed,
                at_index=bar.index,
                at_unix=bar.unix_time,
            )

        # Formation takes priority if this is also the maximum bar.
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

        # Too much time passed without enough inside candles.
        if updated.bars_since_start >= self.max_candidate_bars:
            failed = replace(
                updated,
                state="failed",
                fail_reason="stagnated",
                exit_index=bar.index,
                exit_unix=bar.unix_time,
                exit_price=round(bar.close, 5),
            )
            self._finish_active_pair()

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

        # A confirmed range only ends after same-side outside closes.
        if updated.candles_outside_run >= self.exit_hold_bars:
            exited = replace(
                updated,
                state="exited",
                exit_index=bar.index,
                exit_unix=bar.unix_time,
                exit_price=round(bar.close, 5),
                exit_direction=_exit_direction(updated.outside_run_side),
            )
            self._finish_active_pair()

            return ConsolidationEvent(
                kind="exited",
                record=exited,
                at_index=bar.index,
                at_unix=bar.unix_time,
            )

        self._active = updated
        return None

    # ══════════════════════════════════════════════════════════
    # Shared candle processing
    # ══════════════════════════════════════════════════════════
    def _update_record_for_bar(
        self,
        record: ConsolidationRecord,
        bar: Candle,
    ) -> ConsolidationRecord:
        """Process one candle against the active range box."""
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
        wick_out = body_inside and (wick_above or wick_below)

        position, zone = _zone(
            price=bar.close,
            low=record.range_low,
            high=record.range_high,
        )

        # Outside closes must be on the same side to build a run.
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
                # First outside close, or price crossed from the other side.
                outside_run = 1

            outside_run_side = close_side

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
                max(0.0, bar.high - record.range_high) / self.pip_size
            )
            overshoot_below = (
                max(0.0, record.range_low - bar.low) / self.pip_size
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

        is_equilibrium_touch = body_inside and zone == "equilibrium"

        return replace(
            record,
            candles_inside=record.candles_inside + (1 if body_inside else 0),
            wick_out_count=record.wick_out_count + (1 if wick_out else 0),
            candles_outside_run=outside_run,
            outside_run_side=outside_run_side,
            equilibrium_touches=(
                record.equilibrium_touches + 1
                if is_equilibrium_touch
                else record.equilibrium_touches
            ),
            bars_since_start=record.bars_since_start + 1,
            last_price=round(bar.close, 5),
            position=round(position, 3),
            zone=zone,
            wick_events=wick_events,
            close_events=close_events,
        )

    def _finish_active_pair(self) -> None:
        """
        End the active pair and move to the next pair in order.

        The next pair does not start on the current candle. It is
        checked on the next `on_bar()` call.
        """
        self._active = None
        self._state = "IDLE"
        self._cursor += 1


# ═══════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════
def _is_after_anchor(
    bar: Candle,
    record: ConsolidationRecord,
) -> bool:
    """
    A candle is eligible only after the pair anchor.

    Both checks are included intentionally. The candle must have an
    index and Unix time later than the confirmed anchor swing.
    """
    return (
        bar.index > record.anchor_index
        and bar.unix_time > record.anchor_unix
    )


def _pair_label(pair_index: int) -> str:
    """
    Human-friendly pair label for logs.

    0 -> a-b
    1 -> b-c
    2 -> c-d
    ...
    24 -> y-z

    Larger values use pair_N.
    """
    if 0 <= pair_index < 25:
        return (
            f"{chr(ord('a') + pair_index)}-"
            f"{chr(ord('a') + pair_index + 1)}"
        )
    return f"pair_{pair_index}"


def _exit_direction(outside_run_side: Optional[str]) -> Optional[str]:
    """Turn 'above'/'below' into 'up'/'down'."""
    if outside_run_side == "above":
        return "up"
    if outside_run_side == "below":
        return "down"
    return None


def _zone(price: float, low: float, high: float) -> tuple[float, str]:
    """
    Return price position and zone inside a range.

    Example for range 0–100:
        0–40     discount
        40–60    equilibrium
        60–100   premium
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
) -> ConsolidationTracker:
    """
    Build a consolidation tracker.

    Defaults:
        maximum pair size: 60 pips
        candles required inside: 8
        same-side outside closes required: 2
        maximum candidate duration: 30 bars
    """
    return ConsolidationTracker(
        symbol=symbol,
        tf=tf,
        pip_size=pip_size,
        max_range_pips=max_range_pips,
    )


__all__ = [
    "CloseEvent",
    "ConsolidationEvent",
    "ConsolidationRecord",
    "ConsolidationTracker",
    "DEFAULT_EXIT_HOLD_BARS",
    "DEFAULT_MAX_CANDIDATE_BARS",
    "DEFAULT_MAX_RANGE_PIPS",
    "DEFAULT_MIN_CANDLES_INSIDE",
    "WickEvent",
    "make_tracker",
]
