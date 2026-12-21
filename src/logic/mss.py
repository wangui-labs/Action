# src/logic/mss.py
"""
Market Structure Shift (MSS) — forward-moving tracker.

REPLACES the stateless measure() scanner. The tracker is a stateful object
that processes one closed bar at a time and returns only the events for
that bar.

THE PATTERN (bullish, down → up):
    ① reference low  L1  — an earlier confirmed swing low
    ② target high    H1  — the most recent swing high before the trigger
    ③ trigger low    L2  — a later swing low BELOW L1  (the sweep)
    ④ price closes ABOVE H1 → bullish MSS confirmed

THE PATTERN (bearish, up → down):
    ① reference high H1
    ② target low     L1
    ③ trigger high   H2  — a later swing high ABOVE H1
    ④ price closes BELOW L1 → bearish MSS confirmed

SWEEP ≠ MSS:
    Taking out the reference low/high is a SETUP, not a shift.
    The shift is confirmed only by a CLOSE through the target.

CANDIDATE STATES:
    pending     — sweep happened, watching for the break
    confirmed   — a close passed the target
    expired     — 7-day window passed without a break
    invalidated — replaced by a newer candidate in the same direction

EXPIRY:
    7 days from candidate creation (DEFAULT_CONFIRMATION_WINDOW_S).
    Candidate creation time = the bar's unix_time when the trigger swing
    became known (the current bar in on_bar), NOT the swing candle's own
    unix_time.

NO ATR FILTER:
    Confirmation is bare: close > target (bullish) or close < target
    (bearish). The 7-day expiry is the only time filter.

ONE PENDING CANDIDATE PER DIRECTION:
    A new LL replaces the pending bullish candidate (old one is
    invalidated with reason="replaced_by_newer_sweep").
    A new HH replaces the pending bearish candidate.

INTERNAL ONLY (for now):
    Every candidate is structure_level="internal". External candidates
    (older swept references → larger targets) will be added later. The
    structure_level field exists on every event as a forward-compatibility
    placeholder.

TIME SAFETY:
    on_bar uses only the current bar's close/unix_time and the current
    swing list. The tracker does not look ahead.

THE API:
    from src.logic.mss import MSSTracker, MSSEvent
    tracker = MSSTracker(symbol="XAUUSDm", tf="1m")
    tracker.seed(initial_swings)        # live-only: mark history as seen
    for bar, swings in stream:
        events = tracker.on_bar(bar=bar, swings=swings)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Sequence


log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════
# TUNABLES
# ═══════════════════════════════════════════════════════════════════

DEFAULT_CONFIRMATION_WINDOW_S = 7 * 24 * 60 * 60   # 604,800 s (7 days)


# ═══════════════════════════════════════════════════════════════════
# EVENT — the payload shape (self-contained, no imports from analysis/)
# ═══════════════════════════════════════════════════════════════════

@dataclass(frozen=True, slots=True)
class MSSEvent:
    """
    One MSS observation — pending, confirmed, expired, or invalidated.

    status values:
        "pending"      the sweep happened — watching for a close past target
        "confirmed"    a close passed the target
        "expired"      7-day window passed without a break
        "invalidated"  replaced by a newer candidate (same direction)
    """
    symbol: str
    tf: str
    direction: str              # "bullish" | "bearish"
    structure_level: str        # "internal" (external later)
    status: str                 # "pending" | "confirmed" | "expired" | "invalidated"

    # reference — the swept swing
    reference_price: float
    reference_index: int
    reference_unix: int

    # trigger — the sweep swing (LL / HH)
    trigger_price: float
    trigger_index: int
    trigger_unix: int

    # target — the break level
    target_price: float
    target_index: int
    target_unix: int

    # lifecycle timestamps
    created_unix: int
    detected_unix: int
    detected_index: int

    # confirmed details — populated on status="confirmed"
    confirm_price: Optional[float] = None
    confirm_index: Optional[int] = None
    confirm_unix: Optional[int] = None
    atr_at_break: Optional[float] = None

    # invalidated details — populated on status="invalidated"
    invalidated_reason: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "tf": self.tf,
            "direction": self.direction,
            "structure_level": self.structure_level,
            "status": self.status,
            "reference_price": round(self.reference_price, 5),
            "reference_index": self.reference_index,
            "reference_unix": self.reference_unix,
            "trigger_price": round(self.trigger_price, 5),
            "trigger_index": self.trigger_index,
            "trigger_unix": self.trigger_unix,
            "target_price": round(self.target_price, 5),
            "target_index": self.target_index,
            "target_unix": self.target_unix,
            "created_unix": self.created_unix,
            "detected_unix": self.detected_unix,
            "detected_index": self.detected_index,
            "confirm_price": (round(self.confirm_price, 5)
                              if self.confirm_price is not None else None),
            "confirm_index": self.confirm_index,
            "confirm_unix": self.confirm_unix,
            "atr_at_break": (round(self.atr_at_break, 4)
                             if self.atr_at_break is not None else None),
            "invalidated_reason": self.invalidated_reason,
        }


# ═══════════════════════════════════════════════════════════════════
# STATE — pending candidate + tracker state
# ═══════════════════════════════════════════════════════════════════

@dataclass(frozen=True, slots=True)
class MSSPendingCandidate:
    """One candidate waiting for confirmation. Immutable."""
    direction: str
    structure_level: str
    reference_price: float
    reference_index: int
    reference_unix: int
    trigger_price: float
    trigger_index: int
    trigger_unix: int
    target_price: float
    target_index: int
    target_unix: int
    created_index: int
    created_unix: int
    expiry_unix: int


@dataclass(frozen=True, slots=True)
class MSSState:
    """
    Everything the tracker remembers between bars.

    pending_bullish / pending_bearish — at most ONE per direction
    seen_swings                       — (index, swing_type) already processed
    """
    pending_bullish: Optional[MSSPendingCandidate] = None
    pending_bearish: Optional[MSSPendingCandidate] = None
    seen_swings: frozenset[tuple[int, str]] = frozenset()


# ═══════════════════════════════════════════════════════════════════
# HELPERS — pure
# ═══════════════════════════════════════════════════════════════════

def _find_nearest_prior_same_type(swings, index: int, swing_type: str):
    """
    The most recent swing of `swing_type` with sw.index < `index`.
    `swings` is sorted ascending by index (compressed swing list).
    """
    best = None
    for sw in swings:
        if sw.index >= index:
            break
        if sw.swing_type == swing_type:
            best = sw
    return best


def _atr_at(bars: Sequence, end_pos: int, period: int = 14) -> float:
    """Wilder's ATR ending at list position `end_pos`. Context only."""
    start = end_pos - period + 1
    if start < 1:
        return 0.0
    trs = []
    for i in range(start, end_pos + 1):
        b = bars[i]
        prev_close = bars[i - 1].close
        trs.append(max(b.high - b.low, abs(b.high - prev_close),
                       abs(b.low - prev_close)))
    return float(sum(trs) / len(trs)) if trs else 0.0


# ═══════════════════════════════════════════════════════════════════
# TRACKER
# ═══════════════════════════════════════════════════════════════════

class MSSTracker:
    """
    Forward-moving MSS tracker. Stateful across bars.

    Call on_bar() once per closed bar. It returns ONLY the events for
    that bar — 0 to ~4 events typically.

    Usage:
        tracker = MSSTracker(symbol="XAUUSDm", tf="1m")
        tracker.seed(initial_swings)          # live-only: mark history seen
        for bar, swings in stream:
            for ev in tracker.on_bar(bar=bar, swings=swings):
                ...
    """

    def __init__(
        self,
        *,
        symbol: str,
        tf: str,
        confirmation_window_s: int = DEFAULT_CONFIRMATION_WINDOW_S,
    ):
        self.symbol = symbol
        self.tf = tf
        self.window_s = int(confirmation_window_s)
        self._state = MSSState()

    # ── seed (live-only startup) ───────────────────────────────
    def seed(self, swings) -> None:
        """
        Mark all currently-visible swings as seen — no candidates created.

        For live-only startup (no catch-up): call once with the current
        swing list so history isn't re-processed as "new" on the first
        on_bar().

        In normal flow (catch-up → live), do NOT call seed() — the
        tracker should process the full catch-up history so historical
        candidates are created and confirmed/expired as the cursor
        advances. After catch-up the tracker is already warm.
        """
        seen = self._state.seen_swings | {
            (sw.index, sw.swing_type) for sw in swings
        }
        self._state = MSSState(
            pending_bullish=self._state.pending_bullish,
            pending_bearish=self._state.pending_bearish,
            seen_swings=seen,
        )

    # ── public per-bar entry ───────────────────────────────────
    def on_bar(self, *, bar, swings) -> list[MSSEvent]:
        """
        Process one closed bar + the current compressed swing list.

        `bar`    — Candle (needs .close, .index, .unix_time, .symbol, .timeframe)
        `swings` — compressed swing list sorted ascending by index
                   (each has .index, .swing_type, .price, .unix_time)

        Returns a list of MSSEvent for THIS bar.
        """
        events: list[MSSEvent] = []
        now_unix = int(bar.unix_time)
        close = float(bar.close)

        # ── 1. new swings → maybe create candidates ────────────
        new_swings = [
            sw for sw in swings
            if (sw.index, sw.swing_type) not in self._state.seen_swings
        ]
        seen = self._state.seen_swings | {
            (sw.index, sw.swing_type) for sw in new_swings
        }

        for sw in new_swings:
            if sw.swing_type == "swing_low":
                cand = self._try_bullish_candidate(sw, swings, bar)
                if cand is not None:
                    if self._state.pending_bullish is not None:
                        events.append(self._invalidated_event(
                            self._state.pending_bullish,
                            reason="replaced_by_newer_sweep",
                            bar=bar,
                        ))
                    self._state = MSSState(
                        pending_bullish=cand,
                        pending_bearish=self._state.pending_bearish,
                        seen_swings=self._state.seen_swings,
                    )
                    events.append(self._pending_event(cand, bar))
            elif sw.swing_type == "swing_high":
                cand = self._try_bearish_candidate(sw, swings, bar)
                if cand is not None:
                    if self._state.pending_bearish is not None:
                        events.append(self._invalidated_event(
                            self._state.pending_bearish,
                            reason="replaced_by_newer_sweep",
                            bar=bar,
                        ))
                    self._state = MSSState(
                        pending_bullish=self._state.pending_bullish,
                        pending_bearish=cand,
                        seen_swings=self._state.seen_swings,
                    )
                    events.append(self._pending_event(cand, bar))

        # ── 2. check pending candidates against this bar's close ─
        if (self._state.pending_bullish is not None
                and close > self._state.pending_bullish.target_price):
            events.append(self._confirmed_event(
                self._state.pending_bullish, bar, swings,
            ))
            self._state = MSSState(
                pending_bullish=None,
                pending_bearish=self._state.pending_bearish,
                seen_swings=self._state.seen_swings,
            )

        if (self._state.pending_bearish is not None
                and close < self._state.pending_bearish.target_price):
            events.append(self._confirmed_event(
                self._state.pending_bearish, bar, swings,
            ))
            self._state = MSSState(
                pending_bullish=self._state.pending_bullish,
                pending_bearish=None,
                seen_swings=self._state.seen_swings,
            )

        # ── 3. expire past their window ─────────────────────────
        if (self._state.pending_bullish is not None
                and now_unix > self._state.pending_bullish.expiry_unix):
            events.append(self._expired_event(
                self._state.pending_bullish, bar,
            ))
            self._state = MSSState(
                pending_bullish=None,
                pending_bearish=self._state.pending_bearish,
                seen_swings=self._state.seen_swings,
            )

        if (self._state.pending_bearish is not None
                and now_unix > self._state.pending_bearish.expiry_unix):
            events.append(self._expired_event(
                self._state.pending_bearish, bar,
            ))
            self._state = MSSState(
                pending_bullish=self._state.pending_bullish,
                pending_bearish=None,
                seen_swings=self._state.seen_swings,
            )

        # ── 4. update seen_swings (final) ───────────────────────
        self._state = MSSState(
            pending_bullish=self._state.pending_bullish,
            pending_bearish=self._state.pending_bearish,
            seen_swings=seen,
        )

        return events

    # ── candidate construction ─────────────────────────────────
    def _try_bullish_candidate(self, trigger_low, swings, bar):
        """
        trigger_low is a new swing_low. Valid setup requires:
            reference = nearest prior swing_low
            trigger_low.price < reference.price     (a lower low)
            target = nearest prior swing_high before the trigger
        """
        ref = _find_nearest_prior_same_type(swings, trigger_low.index, "swing_low")
        if ref is None:
            return None
        if not (trigger_low.price < ref.price):
            return None

        target = _find_nearest_prior_same_type(swings, trigger_low.index, "swing_high")
        if target is None:
            return None

        created_unix = int(bar.unix_time)
        return MSSPendingCandidate(
            direction="bullish",
            structure_level="internal",
            reference_price=float(ref.price),
            reference_index=int(ref.index),
            reference_unix=int(ref.unix_time),
            trigger_price=float(trigger_low.price),
            trigger_index=int(trigger_low.index),
            trigger_unix=int(trigger_low.unix_time),
            target_price=float(target.price),
            target_index=int(target.index),
            target_unix=int(target.unix_time),
            created_index=int(bar.index),
            created_unix=created_unix,
            expiry_unix=created_unix + self.window_s,
        )

    def _try_bearish_candidate(self, trigger_high, swings, bar):
        """Mirror of _try_bullish_candidate — for a new swing_high."""
        ref = _find_nearest_prior_same_type(swings, trigger_high.index, "swing_high")
        if ref is None:
            return None
        if not (trigger_high.price > ref.price):
            return None

        target = _find_nearest_prior_same_type(swings, trigger_high.index, "swing_low")
        if target is None:
            return None

        created_unix = int(bar.unix_time)
        return MSSPendingCandidate(
            direction="bearish",
            structure_level="internal",
            reference_price=float(ref.price),
            reference_index=int(ref.index),
            reference_unix=int(ref.unix_time),
            trigger_price=float(trigger_high.price),
            trigger_index=int(trigger_high.index),
            trigger_unix=int(trigger_high.unix_time),
            target_price=float(target.price),
            target_index=int(target.index),
            target_unix=int(target.unix_time),
            created_index=int(bar.index),
            created_unix=created_unix,
            expiry_unix=created_unix + self.window_s,
        )

    # ── event builders ─────────────────────────────────────────
    def _pending_event(self, cand: MSSPendingCandidate, bar) -> MSSEvent:
        return MSSEvent(
            symbol=self.symbol, tf=self.tf,
            direction=cand.direction,
            structure_level=cand.structure_level,
            status="pending",
            reference_price=cand.reference_price,
            reference_index=cand.reference_index,
            reference_unix=cand.reference_unix,
            trigger_price=cand.trigger_price,
            trigger_index=cand.trigger_index,
            trigger_unix=cand.trigger_unix,
            target_price=cand.target_price,
            target_index=cand.target_index,
            target_unix=cand.target_unix,
            created_unix=cand.created_unix,
            detected_unix=int(bar.unix_time),
            detected_index=int(bar.index),
        )

    def _confirmed_event(self, cand: MSSPendingCandidate, bar, swings) -> MSSEvent:
        # ATR at the confirm bar — context only, not a filter
        atr = None
        try:
            if swings:
                atr = _atr_at(list(swings), len(swings) - 1, 14) or None
        except Exception:
            atr = None
        return MSSEvent(
            symbol=self.symbol, tf=self.tf,
            direction=cand.direction,
            structure_level=cand.structure_level,
            status="confirmed",
            reference_price=cand.reference_price,
            reference_index=cand.reference_index,
            reference_unix=cand.reference_unix,
            trigger_price=cand.trigger_price,
            trigger_index=cand.trigger_index,
            trigger_unix=cand.trigger_unix,
            target_price=cand.target_price,
            target_index=cand.target_index,
            target_unix=cand.target_unix,
            created_unix=cand.created_unix,
            detected_unix=int(bar.unix_time),
            detected_index=int(bar.index),
            confirm_price=float(bar.close),
            confirm_index=int(bar.index),
            confirm_unix=int(bar.unix_time),
            atr_at_break=atr,
        )

    def _expired_event(self, cand: MSSPendingCandidate, bar) -> MSSEvent:
        return MSSEvent(
            symbol=self.symbol, tf=self.tf,
            direction=cand.direction,
            structure_level=cand.structure_level,
            status="expired",
            reference_price=cand.reference_price,
            reference_index=cand.reference_index,
            reference_unix=cand.reference_unix,
            trigger_price=cand.trigger_price,
            trigger_index=cand.trigger_index,
            trigger_unix=cand.trigger_unix,
            target_price=cand.target_price,
            target_index=cand.target_index,
            target_unix=cand.target_unix,
            created_unix=cand.created_unix,
            detected_unix=int(bar.unix_time),
            detected_index=int(bar.index),
        )

    def _invalidated_event(self, cand: MSSPendingCandidate, *, reason: str,
                           bar) -> MSSEvent:
        return MSSEvent(
            symbol=self.symbol, tf=self.tf,
            direction=cand.direction,
            structure_level=cand.structure_level,
            status="invalidated",
            reference_price=cand.reference_price,
            reference_index=cand.reference_index,
            reference_unix=cand.reference_unix,
            trigger_price=cand.trigger_price,
            trigger_index=cand.trigger_index,
            trigger_unix=cand.trigger_unix,
            target_price=cand.target_price,
            target_index=cand.target_index,
            target_unix=cand.target_unix,
            created_unix=cand.created_unix,
            detected_unix=int(bar.unix_time),
            detected_index=int(bar.index),
            invalidated_reason=reason,
        )


__all__ = [
    "MSSEvent",
    "MSSPendingCandidate",
    "MSSState",
    "MSSTracker",
    "DEFAULT_CONFIRMATION_WINDOW_S",
]