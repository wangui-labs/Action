# src/data_structures/structures.py
"""
Logic structures — the nouns the engines reason about.

No imports from logic/ or analysis/. No event bus. No I/O. No execution.
This is the bottom of the dependency stack.

SECTIONS
────────
    1. MARKET DATA       Candle
    2. GEOMETRY          equilibrium_price, retracement_pct, zone_for_leg
    3. SWING TYPES       SwingCompare, SwingType
    4. FRACTAL NOUNS     FractalNode, SwingPair, FractalResult,
                         CompressedSwing, FullFractalResult
    5. LEG NOUNS         CandidateLeg
    6. CONSOLIDATION     WickEvent, CloseEvent, ConsolidationRecord,
                         ConsolidationEvent

To add a new structure: pick the section it belongs to, add it there.
Don't add imports from logic/ or analysis/ — this file is the bottom.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Optional


# ═══════════════════════════════════════════════════════════════════
# 1. MARKET DATA
# ═══════════════════════════════════════════════════════════════════

@dataclass
class Candle:
    """One closed OHLC bar — the atomic input to every engine."""
    index: int
    open_time: datetime
    symbol: str
    timeframe: str
    unix_time: int
    utc_time: datetime
    ny_time: datetime
    open: float
    high: float
    low: float
    close: float
    tick_volume: int
    source_indices: tuple[int, ...] = ()


# ═══════════════════════════════════════════════════════════════════
# 2. GEOMETRY — pure helpers, no state
# ═══════════════════════════════════════════════════════════════════

def equilibrium_price(start: float, end: float) -> float:
    """The 50% midpoint of a leg from `start` to `end`."""
    return (start + end) / 2.0


def retracement_pct(price: float, a_price: float, b_price: float) -> float:
    """
    Retracement percentage r ∈ [0, 1].

    A = 100% end (origin), B = 0% end (extreme).
    r = 0 at B, r = 1 at A. Works for both up and down legs.
    """
    span = a_price - b_price
    if span == 0:
        return 0.5
    return (price - b_price) / span


def zone_for_leg(price: float, a_price: float, b_price: float) -> str:
    """
    Classify price into one of five zones relative to the leg A→B.

        beyond_b      r < 0            price beyond the extreme (extension)
        discount      0 ≤ r < 0.49     between B and eq
        equilibrium   0.49 ≤ r ≤ 0.51  at the 50% midpoint
        premium       0.51 < r ≤ 1.0   between eq and A
        beyond_a      r > 1.0          beyond origin (reversal territory)
    """
    r = retracement_pct(price, a_price, b_price)
    if r < 0.0:
        return "beyond_b"
    if r < 0.49:
        return "discount"
    if r <= 0.51:
        return "equilibrium"
    if r <= 1.0:
        return "premium"
    return "beyond_a"


# ═══════════════════════════════════════════════════════════════════
# 3. SWING TYPES
# ═══════════════════════════════════════════════════════════════════

SwingCompare = Literal["HH", "HL", "LH", "LL", "first"]
SwingType    = Literal["swing_high", "swing_low"]


# ═══════════════════════════════════════════════════════════════════
# 4. FRACTAL NOUNS
# ═══════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class FractalNode:
    """One swing point (high or low), with optional structure labels."""
    index: int
    price: float
    swing_type: SwingType
    symbol: str
    timeframe: str
    unix_time: int
    ny_time: datetime

    compare: SwingCompare = "first"
    reference_index: Optional[int] = None
    between_index: Optional[int] = None

    @property
    def is_higher(self) -> bool:
        return self.compare in ("HH", "HL")

    @property
    def is_lower(self) -> bool:
        return self.compare in ("LL", "LH")

    @property
    def has_intermediate(self) -> bool:
        return self.between_index is not None

    @property
    def is_valid_extreme(self) -> bool:
        return self.compare in ("HH", "LL") and self.has_intermediate


@dataclass(frozen=True)
class SwingPair:
    """Two adjacent opposite-type swings."""
    start: FractalNode
    end: FractalNode

    @property
    def direction(self) -> Literal["up", "down"]:
        return "up" if self.end.price > self.start.price else "down"

    @property
    def price_amplitude(self) -> float:
        return abs(self.end.price - self.start.price)

    @property
    def time_duration_minutes(self) -> float:
        return (self.end.unix_time - self.start.unix_time) / 60.0

    @property
    def symbol(self) -> str:
        return self.start.symbol

    @property
    def timeframe(self) -> str:
        return self.start.timeframe

    @property
    def low_node(self) -> FractalNode:
        return self.start if self.start.swing_type == "swing_low" else self.end

    @property
    def high_node(self) -> FractalNode:
        return self.start if self.start.swing_type == "swing_high" else self.end

    @property
    def range_low(self) -> float:
        return self.low_node.price

    @property
    def range_high(self) -> float:
        return self.high_node.price

    @property
    def range_width(self) -> float:
        return self.range_high - self.range_low

    # ── anchor — the most recent confirmed swing (the pair's end) ──
    # Used by the consolidation tracker: counting begins after this.

    @property
    def anchor_node(self) -> FractalNode:
        """The anchor — the pair's end swing (the most recent confirmed)."""
        return self.end

    @property
    def anchor_index(self) -> int:
        return self.end.index

    @property
    def anchor_unix(self) -> int:
        return self.end.unix_time


@dataclass(frozen=True)
class FractalResult:
    """Complete fractal output for one call. Frozen, self-contained."""
    nodes: list[FractalNode]
    pairs: list[SwingPair]

    @property
    def highs(self) -> list[FractalNode]:
        return [n for n in self.nodes if n.swing_type == "swing_high"]

    @property
    def lows(self) -> list[FractalNode]:
        return [n for n in self.nodes if n.swing_type == "swing_low"]

    @property
    def valid_extremes(self) -> list[FractalNode]:
        return [n for n in self.nodes if n.is_valid_extreme]

    @property
    def last_high(self) -> Optional[FractalNode]:
        for n in reversed(self.nodes):
            if n.swing_type == "swing_high":
                return n
        return None

    @property
    def last_low(self) -> Optional[FractalNode]:
        for n in reversed(self.nodes):
            if n.swing_type == "swing_low":
                return n
        return None

    @property
    def last_pair(self) -> Optional[SwingPair]:
        return self.pairs[-1] if self.pairs else None

    def summary(self) -> str:
        highs = sum(1 for n in self.nodes if n.swing_type == "swing_high")
        lows  = sum(1 for n in self.nodes if n.swing_type == "swing_low")
        valid = sum(1 for n in self.nodes if n.is_valid_extreme)
        return (f"nodes={len(self.nodes)} (H={highs} L={lows} valid={valid})  "
                f"pairs={len(self.pairs)}")

    def recent_pairs(self, n: int = 5) -> list[SwingPair]:
        return self.pairs[-n:] if self.pairs else []


@dataclass(frozen=True)
class CompressedSwing:
    """A swing after collapsing same-type adjacency to its extreme."""
    index: int
    price: float
    swing_type: SwingType
    compare: SwingCompare
    reference_index: Optional[int]
    symbol: str
    timeframe: str
    unix_time: int
    ny_time: datetime
    collapsed_from: tuple[int, ...] = ()

    @property
    def is_valid_extreme(self) -> bool:
        return self.compare in ("HH", "LL")


@dataclass(frozen=True)
class FullFractalResult:
    """All four views of the fractal pipeline for one window snapshot."""
    nodes:      list[FractalNode]
    labeled:    list[FractalNode]
    compressed: list[CompressedSwing]
    pairs:      list[SwingPair]

    def summary(self) -> str:
        return (f"raw={len(self.nodes)}  labeled={len(self.labeled)}  "
                f"compressed={len(self.compressed)}  pairs={len(self.pairs)}")


# ═══════════════════════════════════════════════════════════════════
# 5. LEG NOUNS (domain state — NOT event payloads)
# ═══════════════════════════════════════════════════════════════════

@dataclass
class CandidateLeg:
    """A leg being tracked — mutable (end extends on new extremes)."""
    symbol: str
    tf: str
    direction: str          # "down" or "up"
    start_price: float
    start_unix: int
    end_price: float
    end_unix: int
    started_at_unix: int

    confirmed_at_price:    float | None = None
    confirmed_at_unix:     int   | None = None
    pending_classification: bool         = False

    @property
    def equilibrium(self) -> float:
        return equilibrium_price(self.start_price, self.end_price)

    @property
    def leg_size(self) -> float:
        return abs(self.start_price - self.end_price)

    @property
    def duration_bars(self) -> int:
        from src.pipeline.settings import TF_MINUTES
        bar_seconds = TF_MINUTES[self.tf] * 60
        if bar_seconds <= 0:
            return 0
        return max(0, (self.end_unix - self.start_unix) // bar_seconds)


# ═══════════════════════════════════════════════════════════════════
# 6. CONSOLIDATION NOUNS (domain state — NOT event payloads)
# ═══════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class WickEvent:
    """A candle body stayed inside, but its wick crossed the range."""
    index: int
    unix: int
    side: str                       # "above" | "below" | "both"
    bar_high: float
    bar_low: float
    overshoot_above: float
    overshoot_below: float


@dataclass(frozen=True)
class CloseEvent:
    """A candle closed outside the range."""
    index: int
    unix: int
    close: float
    side: str                       # "above" | "below"
    overshoot: float
    run_count: int


@dataclass(frozen=True)
class ConsolidationRecord:
    """
    State + event history for one accepted SwingPair.

    The domain state for a consolidation range — range box, swings,
    anchor, counts, side events, terminal result.
    """
    symbol: str
    tf: str
    pair_index: int
    pair_label: str
    range_low: float
    range_high: float
    range_pips: float
    low_swing_index: int
    low_swing_unix: int
    low_swing_price: float
    high_swing_index: int
    high_swing_unix: int
    high_swing_price: float
    anchor_index: int
    anchor_unix: int
    start_index: int
    start_unix: int
    state: str = "candidate"        # candidate | confirmed | failed | exited
    candles_inside: int = 0
    wick_out_count: int = 0
    candles_outside_run: int = 0
    outside_run_side: Optional[str] = None
    equilibrium_touches: int = 0
    bars_since_start: int = 0
    last_price: float = 0.0
    position: float = 0.5
    zone: str = "equilibrium"
    wick_events: tuple[WickEvent, ...] = ()
    close_events: tuple[CloseEvent, ...] = ()
    exit_index: Optional[int] = None
    exit_unix: Optional[int] = None
    exit_price: Optional[float] = None
    exit_direction: Optional[str] = None
    fail_reason: Optional[str] = None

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
        """One-line range summary — for logs."""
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


@dataclass(frozen=True)
class ConsolidationEvent:
    """
    The pure output of ConsolidationTracker.on_bar().

    kind: pair_checked | started | formed | failed | exited
    record: populated for started/formed/failed/exited; None for pair_checked
    """
    kind: str
    at_index: int
    at_unix: int
    record: Optional[ConsolidationRecord] = None
    pair_index: int = -1
    pair_label: str = ""
    range_low: Optional[float] = None
    range_high: Optional[float] = None
    range_pips: Optional[float] = None
    anchor_index: Optional[int] = None
    anchor_unix: Optional[int] = None
    check_result: Optional[str] = None       # accepted | width_reject | invalid_range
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
        """Flat data for a DataFrame, CSV, or replay log."""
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
            "equilibrium_touches": record.equilibrium_touches if record else 0,
            "outside_close_run": record.candles_outside_run if record else 0,
            "outside_run_side": record.outside_run_side if record else None,
            "bars_since_start": record.bars_since_start if record else 0,
            "exit_index": record.exit_index if record else None,
            "exit_unix": record.exit_unix if record else None,
            "exit_price": record.exit_price if record else None,
            "exit_direction": record.exit_direction if record else None,
            "fail_reason": record.fail_reason if record else None,
        }