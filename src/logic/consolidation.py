# src/logic/consolidation.py
"""
Consolidation — forward-looking range tracker with ordered pair traversal.

THE SPEC
────────
  A range is:
    · a SwingPair from fractals.py whose low↔high width is within
      [min_swing_pips, max_range_pips] for the given TF
    · that gathers ≥ min_candles_inside body-inside bars BEFORE
      breaking out (≥ exit_hold_bars consecutive closes outside)

  Ranges are tried IN ORDER from the swing list:
    pair a-b → pair b-c → pair c-d → pair d-e → …
  When a pair fails (width out of bounds / early exit / stagnation),
  the cursor advances by ONE and the next pair is tried.
  No skipping. No overlap. Only one active range at a time.

FAILURE MODES
─────────────
  width_reject   : pair range_width not in [min, max] pips
  early_exit     : ≥2 consecutive closes outside before 8 inside
  stagnated      : ≥30 bars total without reaching 8 inside

EVENT KINDS
───────────
  started   : a qualifying pair became a candidate range
  formed    : candidate reached min_candles_inside body-inside bars
  exited    : CONFIRMED range closed outside on ≥2 consecutive bars
  failed    : candidate abandoned (early_exit or stagnated)

LIFECYCLE
─────────
  IDLE ──(qualifying pair)──► CANDIDATE ──(8 inside)──► CONFIRMED
    ▲                            │                        │
    │                            │ (early exit             │ (2 closes outside)
    │                            │  or stagnation)         │
    │                            ▼                        ▼
    └────────────────────────(failed)──────────────────(exited)

THE RANGE IS THE PAIR
─────────────────────
  For a SwingPair(low=L, high=H):
    range_low  = L.price  (the swing low)
    range_high = H.price  (the swing high)
    anchor     = max(L.index, H.index)   (the later of the two)

  The candles that DEFINE the swing (from L to H, or H to L) are part
  of the range. Counting `candles_inside` starts on the NEXT bar after
  the anchor — the swing-identifying candles are already "inside" by
  definition of the pair.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from typing import Optional, Sequence

from src.data_structures import Candle
from src.logic.fractals import SwingPair


log = logging.getLogger(__name__)


# ── config defaults ──────────────────────────────────────────────
DEFAULT_MIN_CANDLES_INSIDE = 8
DEFAULT_EXIT_HOLD_BARS      = 2
DEFAULT_MAX_CANDIDATE_BARS  = 30


# ═══════════════════════════════════════════════════════════════════
# Structured side-events for the debug log
# ═══════════════════════════════════════════════════════════════════
@dataclass(frozen=True, slots=True)
class WickEvent:
    """One wick-out: body inside, wick poked outside."""
    index:      int
    unix:       int
    side:       str      # "above" | "below" | "both"
    bar_high:   float
    bar_low:    float
    overshoot_above: float   # how far high exceeded range_high (0 if none)
    overshoot_below: float   # how far low exceeded range_low (0 if none)


@dataclass(frozen=True, slots=True)
class CloseEvent:
    """One close-outside the range."""
    index:      int
    unix:       int
    close:      float
    side:       str      # "above" | "below"
    overshoot:  float    # pips beyond the level
    run_count:  int      # how many consecutive outside closes so far


# ═══════════════════════════════════════════════════════════════════
# ConsolidationRecord — the range state at one point in time
# ═══════════════════════════════════════════════════════════════════
@dataclass(frozen=True, slots=True)
class ConsolidationRecord:
    symbol: str
    tf: str

    # ── the range ─────────────────────────────────────────────
    range_low:   float
    range_high:  float
    range_pips:  float

    # ── the two swings that defined this range ───────────────
    low_swing_index:  int   = -1
    low_swing_unix:   int   = 0
    low_swing_price:  float = 0.0
    high_swing_index: int   = -1
    high_swing_unix:  int   = 0
    high_swing_price: float = 0.0

    # ── state machine ─────────────────────────────────────────
    state: str = "candidate"    # "candidate" | "confirmed" | "exited" | "failed"

    # ── bar accounting ────────────────────────────────────────
    candles_inside:      int = 0
    wick_out_count:      int = 0
    candles_outside_run: int = 0
    bars_since_start:    int = 0

    # ── anchors ───────────────────────────────────────────────
    anchor_index: int = 0
    anchor_unix:  int = 0
    start_index:  int = 0
    start_unix:   int = 0

    # ── current position ──────────────────────────────────────
    last_price: float = 0.0
    position:   float = 0.5
    zone:       str   = "equilibrium"

    # ── structured side-events (for debug log) ────────────────
    wick_events:  tuple = ()
    close_events: tuple = ()

    # ── exit / fail info ──────────────────────────────────────
    exit_index:     Optional[int]   = None
    exit_unix:      Optional[int]   = None
    exit_price:     Optional[float] = None
    exit_direction: Optional[str]   = None    # "up" | "down"
    fail_reason:    Optional[str]   = None    # "early_exit" | "stagnated"

    # ── convenience ───────────────────────────────────────────
    @property
    def is_active(self) -> bool:
        return self.state in ("candidate", "confirmed")

    @property
    def is_confirmed(self) -> bool:
        return self.state == "confirmed"

    @property
    def is_exited(self) -> bool:
        return self.state == "exited"

    @property
    def is_failed(self) -> bool:
        return self.state == "failed"

    @property
    def has_wick_outs(self) -> bool:
        return self.wick_out_count > 0

    def describe(self) -> str:
        """Compact one-line summary."""
        base = (
            f"[{self.range_low:.2f}..{self.range_high:.2f}] "
            f"{self.range_pips:.1f}p state={self.state} "
            f"inside={self.candles_inside} wicks={self.wick_out_count} "
            f"pos={self.position:.2f}({self.zone})"
        )
        if self.state == "exited":
            base += f" exit={self.exit_direction}@{self.exit_price:.2f}"
        if self.state == "failed":
            base += f" fail={self.fail_reason}"
        return base

    def describe_debug(self) -> str:
        """Multi-line full story for the log."""
        # Swings
        swing_str = (
            f"swing_low @{self.low_swing_price:.2f} (idx={self.low_swing_index}, "
            f"unix={self.low_swing_unix})  ↔  "
            f"swing_high @{self.high_swing_price:.2f} (idx={self.high_swing_index}, "
            f"unix={self.high_swing_unix})"
        )

        # Wicks
        if self.wick_events:
            wick_lines = []
            for w in self.wick_events:
                bits = [f"idx={w.index}", f"unix={w.unix}", f"side={w.side}",
                        f"H={w.bar_high:.2f}", f"L={w.bar_low:.2f}"]
                if w.overshoot_above > 0:
                    bits.append(f"+{w.overshoot_above:.2f}p above")
                if w.overshoot_below > 0:
                    bits.append(f"-{w.overshoot_below:.2f}p below")
                wick_lines.append("  · " + "  ".join(bits))
            wick_str = "\n    wicks:\n" + "\n".join(wick_lines)
        else:
            wick_str = "\n    wicks: none"

        # Close events
        if self.close_events:
            close_lines = []
            for c in self.close_events:
                close_lines.append(
                    f"  · idx={c.index}  unix={c.unix}  close={c.close:.2f}  "
                    f"{c.side} by {c.overshoot:.2f}p  (run {c.run_count})"
                )
            close_str = "\n    closes:\n" + "\n".join(close_lines)
        else:
            close_str = "\n    closes: none"

        # Exit / fail
        if self.state == "exited":
            ending = (f"\n    exit: {self.exit_direction} @ {self.exit_price:.2f}  "
                      f"(idx={self.exit_index}, unix={self.exit_unix})")
        elif self.state == "failed":
            ending = f"\n    failed: {self.fail_reason}"
        else:
            ending = ""

        return (
            f"\n    range : {self.range_low:.2f} → {self.range_high:.2f}  "
            f"({self.range_pips:.1f}p)"
            f"\n    swings: {swing_str}"
            f"\n    state : {self.state}  "
            f"inside={self.candles_inside}  wicks={self.wick_out_count}  "
            f"bars={self.bars_since_start}  "
            f"pos={self.position:.2f}({self.zone})"
            f"{wick_str}{close_str}{ending}"
        )


# ═══════════════════════════════════════════════════════════════════
# ConsolidationEvent
# ═══════════════════════════════════════════════════════════════════
@dataclass(frozen=True, slots=True)
class ConsolidationEvent:
    kind: str      # "started" | "formed" | "exited" | "failed"
    record: ConsolidationRecord
    at_index: int
    at_unix:  int

    def describe(self) -> str:
        return f"{self.kind}: {self.record.describe()}"


# ═══════════════════════════════════════════════════════════════════
# ConsolidationTracker
# ═══════════════════════════════════════════════════════════════════
class ConsolidationTracker:
    """
    Per-(symbol, tf) forward-looking range tracker with ordered
    pair traversal.

    Feed every closed bar of this TF, along with the current
    fractal.pairs list for this TF. The tracker:

      · picks qualifying pairs FROM THE SWING LIST, IN ORDER
      · evaluates each one until it confirms or fails
      · on failure, advances cursor by ONE and tries the next pair
      · emits structured events for started/formed/exited/failed
      · remembers every wick-out and every close-outside
    """

    def __init__(
        self,
        *,
        symbol: str,
        tf: str,
        pip_size: float = 1.0,
        min_swing_pips: float = 60.0,
        max_range_pips: float = 500.0,
        min_candles_inside: int = DEFAULT_MIN_CANDLES_INSIDE,
        exit_hold_bars: int = DEFAULT_EXIT_HOLD_BARS,
        max_candidate_bars: int = DEFAULT_MAX_CANDIDATE_BARS,
    ):
        self.symbol = symbol
        self.tf = tf
        self.pip_size = pip_size
        self.min_swing_pips = min_swing_pips
        self.max_range_pips = max_range_pips
        self.min_candles_inside = min_candles_inside
        self.exit_hold_bars = exit_hold_bars
        self.max_candidate_bars = max_candidate_bars

        # state
        self._state: str = "IDLE"            # "IDLE" | "CANDIDATE" | "CONFIRMED"
        self._active: Optional[ConsolidationRecord] = None
        self._cursor: int = 0                # index into the pairs list
        self._consumed_anchors: set[int] = set()

    # ── read-only ─────────────────────────────────────────────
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
    # PUBLIC — one bar in, events out
    # ══════════════════════════════════════════════════════════
    def on_bar(
        self,
        bar: Candle,
        pairs: Sequence[SwingPair],
    ) -> list[ConsolidationEvent]:
        """
        Advance by one bar.

        Returns the events emitted THIS bar (usually empty).
        """
        events: list[ConsolidationEvent] = []

        if self._state == "IDLE":
            evt = self._try_start_next_pair(bar, pairs)
            if evt is not None:
                events.append(evt)
            return events

        if self._state == "CANDIDATE":
            evt = self._advance_candidate(bar)
            if evt is not None:
                events.append(evt)
                # If the candidate failed, try the NEXT pair immediately
                # on the same bar (this is the "no skipping" rule —
                # the cursor advances one at a time, but we don't waste
                # a bar waiting).
                if evt.kind == "failed":
                    evt2 = self._try_start_next_pair(bar, pairs)
                    if evt2 is not None:
                        events.append(evt2)
            return events

        if self._state == "CONFIRMED":
            evt = self._advance_confirmed(bar)
            if evt is not None:
                events.append(evt)
                # After exit, try the NEXT pair on the same bar
                if evt.kind == "exited":
                    evt2 = self._try_start_next_pair(bar, pairs)
                    if evt2 is not None:
                        events.append(evt2)
            return events

        return events

    # ══════════════════════════════════════════════════════════
    # IDLE → try the next pair at cursor
    # ══════════════════════════════════════════════════════════
    def _try_start_next_pair(
        self,
        bar: Candle,
        pairs: Sequence[SwingPair],
    ) -> Optional[ConsolidationEvent]:
        """
        Scan forward from current cursor looking for the next
        qualifying pair. Advance cursor past any pair that:
          · is already consumed, OR
          · has width outside [min_swing_pips, max_range_pips]

        If a qualifying pair is found, start a candidate.
        """
        pairs_list = list(pairs)
        n = len(pairs_list)

        while self._cursor < n:
            pair = pairs_list[self._cursor]
            anchor = max(pair.low_node.index, pair.high_node.index)

            if anchor in self._consumed_anchors:
                self._cursor += 1
                continue

            width_price = pair.range_high - pair.range_low
            if width_price <= 0:
                self._cursor += 1
                continue
            width_pips = width_price / self.pip_size

            # reject if too narrow
            if width_pips < self.min_swing_pips:
                self._cursor += 1
                continue

            # reject if too wide
            if width_pips > self.max_range_pips:
                self._cursor += 1
                continue

            # qualifying — start a candidate
            return self._start_candidate(pair, bar)

        # no more pairs
        return None

    def _start_candidate(
        self,
        pair: SwingPair,
        bar: Candle,
    ) -> ConsolidationEvent:
        low_node = pair.low_node
        high_node = pair.high_node
        anchor = max(low_node.index, high_node.index)
        anchor_unix = (low_node.unix_time if low_node.index == anchor
                       else high_node.unix_time)
        self._consumed_anchors.add(anchor)

        range_low = low_node.price
        range_high = high_node.price
        span = range_high - range_low
        pips = span / self.pip_size
        position, zone = _zone(bar.close, range_low, range_high)

        # NOTE: the swing-identifying candles are already inside the
        # range by definition. We start counting inside bars from the
        # NEXT bar onwards, so count starts at 0.
        rec = ConsolidationRecord(
            symbol=self.symbol, tf=self.tf,
            range_low=round(range_low, 5),
            range_high=round(range_high, 5),
            range_pips=round(pips, 1),
            low_swing_index=low_node.index,
            low_swing_unix=low_node.unix_time,
            low_swing_price=round(low_node.price, 5),
            high_swing_index=high_node.index,
            high_swing_unix=high_node.unix_time,
            high_swing_price=round(high_node.price, 5),
            state="candidate",
            candles_inside=0,
            wick_out_count=0,
            candles_outside_run=0,
            bars_since_start=0,
            anchor_index=anchor,
            anchor_unix=anchor_unix,
            start_index=bar.index,
            start_unix=bar.unix_time,
            last_price=round(bar.close, 5),
            position=round(position, 3),
            zone=zone,
        )
        self._active = rec
        self._state = "CANDIDATE"
        return ConsolidationEvent(
            kind="started", record=rec,
            at_index=bar.index, at_unix=bar.unix_time,
        )

    # ══════════════════════════════════════════════════════════
    # CANDIDATE → advance one bar
    # ══════════════════════════════════════════════════════════
    def _advance_candidate(
        self,
        bar: Candle,
    ) -> Optional[ConsolidationEvent]:
        rec = self._active
        assert rec is not None

        # classify the bar
        body_low = min(bar.open, bar.close)
        body_high = max(bar.open, bar.close)
        body_inside = rec.range_low <= body_low and body_high <= rec.range_high
        close_inside = rec.range_low <= bar.close <= rec.range_high
        wick_above = bar.high > rec.range_high
        wick_below = bar.low < rec.range_low
        is_wick_out = body_inside and (wick_above or wick_below)

        new_inside = rec.candles_inside + (1 if body_inside else 0)
        new_outside_run = 0 if close_inside else rec.candles_outside_run + 1
        new_wick_outs = rec.wick_out_count + (1 if is_wick_out else 0)
        new_bars = rec.bars_since_start + 1
        position, zone = _zone(bar.close, rec.range_low, rec.range_high)

        wick_events = rec.wick_events
        if is_wick_out:
            side = (
                "both" if (wick_above and wick_below) else
                "above" if wick_above else
                "below"
            )
            overshoot_above = max(0.0, bar.high - rec.range_high) / self.pip_size
            overshoot_below = max(0.0, rec.range_low - bar.low) / self.pip_size
            wick_events = rec.wick_events + (WickEvent(
                index=bar.index, unix=bar.unix_time, side=side,
                bar_high=round(bar.high, 5), bar_low=round(bar.low, 5),
                overshoot_above=round(overshoot_above, 2),
                overshoot_below=round(overshoot_below, 2),
            ),)

        close_events = rec.close_events
        if not close_inside and new_outside_run > 0:
            side = "above" if bar.close > rec.range_high else "below"
            overshoot = (
                (bar.close - rec.range_high) if side == "above"
                else (rec.range_low - bar.close)
            ) / self.pip_size
            close_events = rec.close_events + (CloseEvent(
                index=bar.index, unix=bar.unix_time,
                close=round(bar.close, 5), side=side,
                overshoot=round(overshoot, 2),
                run_count=new_outside_run,
            ),)

        # ── failure: early exit ─────────────────────────────
        if new_outside_run >= self.exit_hold_bars:
            failed = replace(
                rec,
                state="failed",
                fail_reason="early_exit",
                candles_inside=new_inside,
                wick_out_count=new_wick_outs,
                candles_outside_run=new_outside_run,
                bars_since_start=new_bars,
                wick_events=wick_events,
                close_events=close_events,
                last_price=round(bar.close, 5),
                position=round(position, 3),
                zone=zone,
                exit_index=bar.index,
                exit_unix=bar.unix_time,
                exit_price=round(bar.close, 5),
                exit_direction=("up" if bar.close > rec.range_high else "down"),
            )
            self._active = None
            self._state = "IDLE"
            self._cursor += 1
            return ConsolidationEvent(
                kind="failed", record=failed,
                at_index=bar.index, at_unix=bar.unix_time,
            )

        # ── formation check ─────────────────────────────────
        formed = new_inside >= self.min_candles_inside

        updated = replace(
            rec,
            state="confirmed" if formed else "candidate",
            candles_inside=new_inside,
            wick_out_count=new_wick_outs,
            candles_outside_run=new_outside_run,
            bars_since_start=new_bars,
            wick_events=wick_events,
            close_events=close_events,
            last_price=round(bar.close, 5),
            position=round(position, 3),
            zone=zone,
        )

        if formed:
            self._active = updated
            self._state = "CONFIRMED"
            return ConsolidationEvent(
                kind="formed", record=updated,
                at_index=bar.index, at_unix=bar.unix_time,
            )

        # ── failure: stagnation ─────────────────────────────
        if new_bars >= self.max_candidate_bars:
            failed = replace(
                updated,
                state="failed",
                fail_reason="stagnated",
                exit_index=bar.index,
                exit_unix=bar.unix_time,
                exit_price=round(bar.close, 5),
            )
            self._active = None
            self._state = "IDLE"
            self._cursor += 1
            return ConsolidationEvent(
                kind="failed", record=failed,
                at_index=bar.index, at_unix=bar.unix_time,
            )

        # still a candidate
        self._active = updated
        return None

    # ══════════════════════════════════════════════════════════
    # CONFIRMED → advance one bar
    # ══════════════════════════════════════════════════════════
    def _advance_confirmed(
        self,
        bar: Candle,
    ) -> Optional[ConsolidationEvent]:
        rec = self._active
        assert rec is not None

        body_low = min(bar.open, bar.close)
        body_high = max(bar.open, bar.close)
        body_inside = rec.range_low <= body_low and body_high <= rec.range_high
        close_inside = rec.range_low <= bar.close <= rec.range_high
        wick_above = bar.high > rec.range_high
        wick_below = bar.low < rec.range_low
        is_wick_out = body_inside and (wick_above or wick_below)

        new_inside = rec.candles_inside + (1 if body_inside else 0)
        new_outside_run = 0 if close_inside else rec.candles_outside_run + 1
        new_wick_outs = rec.wick_out_count + (1 if is_wick_out else 0)
        new_bars = rec.bars_since_start + 1
        position, zone = _zone(bar.close, rec.range_low, rec.range_high)

        wick_events = rec.wick_events
        if is_wick_out:
            side = (
                "both" if (wick_above and wick_below) else
                "above" if wick_above else
                "below"
            )
            overshoot_above = max(0.0, bar.high - rec.range_high) / self.pip_size
            overshoot_below = max(0.0, rec.range_low - bar.low) / self.pip_size
            wick_events = rec.wick_events + (WickEvent(
                index=bar.index, unix=bar.unix_time, side=side,
                bar_high=round(bar.high, 5), bar_low=round(bar.low, 5),
                overshoot_above=round(overshoot_above, 2),
                overshoot_below=round(overshoot_below, 2),
            ),)

        close_events = rec.close_events
        if not close_inside and new_outside_run > 0:
            side = "above" if bar.close > rec.range_high else "below"
            overshoot = (
                (bar.close - rec.range_high) if side == "above"
                else (rec.range_low - bar.close)
            ) / self.pip_size
            close_events = rec.close_events + (CloseEvent(
                index=bar.index, unix=bar.unix_time,
                close=round(bar.close, 5), side=side,
                overshoot=round(overshoot, 2),
                run_count=new_outside_run,
            ),)

        # ── exit check ──────────────────────────────────────
        if new_outside_run >= self.exit_hold_bars:
            direction = "up" if bar.close > rec.range_high else "down"
            exited = replace(
                rec,
                state="exited",
                candles_inside=new_inside,
                wick_out_count=new_wick_outs,
                candles_outside_run=new_outside_run,
                bars_since_start=new_bars,
                wick_events=wick_events,
                close_events=close_events,
                last_price=round(bar.close, 5),
                position=round(position, 3),
                zone=zone,
                exit_index=bar.index,
                exit_unix=bar.unix_time,
                exit_price=round(bar.close, 5),
                exit_direction=direction,
            )
            self._active = None
            self._state = "IDLE"
            self._cursor += 1
            return ConsolidationEvent(
                kind="exited", record=exited,
                at_index=bar.index, at_unix=bar.unix_time,
            )

        # still inside
        self._active = replace(
            rec,
            candles_inside=new_inside,
            wick_out_count=new_wick_outs,
            candles_outside_run=new_outside_run,
            bars_since_start=new_bars,
            wick_events=wick_events,
            close_events=close_events,
            last_price=round(bar.close, 5),
            position=round(position, 3),
            zone=zone,
        )
        return None


# ═══════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════
def _zone(price: float, low: float, high: float) -> tuple[float, str]:
    span = high - low
    if span <= 0:
        return 0.5, "equilibrium"
    pos = (price - low) / span
    if pos < 0.4:
        return pos, "discount"
    if pos > 0.6:
        return pos, "premium"
    return pos, "equilibrium"


def make_tracker(
    symbol: str,
    tf: str,
    *,
    pip_size: float = 1.0,
    min_swing_pips: Optional[float] = None,
) -> ConsolidationTracker:
    """
    Build a tracker with TF-specific defaults.

    If `min_swing_pips` is not given, uses:
        15m → 60
        4h  → 80
        others → 60
    """
    if min_swing_pips is None:
        min_swing_pips = {"15m": 60.0, "4h": 80.0}.get(tf, 60.0)
    return ConsolidationTracker(
        symbol=symbol, tf=tf,
        pip_size=pip_size,
        min_swing_pips=min_swing_pips,
    )


__all__ = [
    "ConsolidationTracker",
    "ConsolidationRecord",
    "ConsolidationEvent",
    "WickEvent",
    "CloseEvent",
    "make_tracker",
    "DEFAULT_MIN_CANDLES_INSIDE",
    "DEFAULT_EXIT_HOLD_BARS",
    "DEFAULT_MAX_CANDIDATE_BARS",
]







"""
### Improvement Note — Consolidation Range Logic

The consolidation tracker should be updated to make range detection more reliable and easier to review in the analysis file.

**Example range:** price is between `0` and `100`.

1. **Start counting after the swing is complete**
   - Do not count the candle that creates the final swing point.
   - If the range is completed at candle `20`, begin checking inside candles at candle `21`.

2. **Count candle bodies inside the range**
   - A candle counts as inside when both its open and close are between `0` and `100`.
   - Example: open `40`, close `60` = inside candle.

3. **Track wick-outs separately**
   - If the candle body is inside but its wick goes outside the range, keep it as an inside candle and log a wick-out.
   - Example: open `50`, close `70`, high `110` = inside candle with a wick above the range.
   - A wick-out alone should not end the range.

4. **Require two closes outside on the same side**
   - A range exits upward only after two consecutive closes above `100`.
   - A range exits downward only after two consecutive closes below `0`.
   - Example: close `105`, then close `112` = confirmed upward exit.
   - Example: close `105`, then close `-5` = not a confirmed exit; reset the outside count because price switched sides.

5. **Log the reason each range ends**
   - `formed`: reached the required number of inside candles.
   - `early_exit`: price closed outside the range twice in the same direction before the range formed.
   - `stagnated`: too many candles passed without enough inside candles.
   - `exited`: a confirmed range closed outside twice in the same direction.

6. **Keep the log easy to check**
   - For every event, record:
     - range low and high;
     - swing/anchor candle index;
     - event candle index;
     - number of inside candles;
     - wick-out count;
     - outside-close count and direction;
     - exit direction or failure reason.

This will make it easier to compare the tracker output against the analysis data and understand exactly why each consolidation was formed, rejected, failed, or exited.

"""
