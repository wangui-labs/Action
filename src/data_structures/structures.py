# src/data_structures/structures.py
"""
Logic structures — the nouns the engines reason about.

No imports from logic/ or analysis/. No event bus. No I/O.
This is the bottom of the dependency stack.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Optional


# ═══════════════════════════════════════════════════════════════════
# MARKET DATA
# ═══════════════════════════════════════════════════════════════════

@dataclass
class Candle:
    index: int  # continuous sequence number — proves the stream has no gaps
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
# GEOMETRY
# ═══════════════════════════════════════════════════════════════════

def equilibrium_price(start: float, end: float) -> float:
    """The 50% midpoint of a leg from `start` to `end`."""
    return (start + end) / 2.0


def retracement_pct(price: float, a_price: float, b_price: float) -> float:
    """
    Retracement percentage r ∈ [0, 1].

    A is the 100% end (origin), B is the 0% end (extreme).
    r = 0 at B, r = 1 at A. Works for both up and down legs.

    r < 0  → price is beyond B (extension)
    r > 1  → price is beyond A (origin broken)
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
# SWING TYPES
# ═══════════════════════════════════════════════════════════════════

SwingCompare = Literal["HH", "HL", "LH", "LL", "first"]
SwingType    = Literal["swing_high", "swing_low"]


# ═══════════════════════════════════════════════════════════════════
# FRACTAL NOUNS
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
    """
    A swing after collapsing same-type adjacency to its extreme.

    Example:
        raw:  high(1), low(2), low(LL)(3), high(4)
        compressed:  high(1), low(3), high(4)

    The `collapsed_from` tuple documents which raw indices were folded
    into this swing.
    """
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
# LEG NOUNS (domain state — NOT event payloads)
# ═══════════════════════════════════════════════════════════════════

@dataclass
class CandidateLeg:
    """
    A leg being tracked. Mutable — end_price/end_unix extend when
    price makes a new extreme in the leg's direction.

    Uses unix_time (not index) for start/end positions.

    Classification fields (populated after confirmation, before classification):
        confirmed_at_price   price when equilibrium was reached
        confirmed_at_unix    unix when equilibrium was reached
        pending_classification  True until the leg is classified
    """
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