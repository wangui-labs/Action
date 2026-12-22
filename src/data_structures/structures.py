# src/data_structures/structures.py
"""
Logic structures — the nouns the engines reason about.

No imports from logic/ or analysis/. No event bus. No I/O. No execution.
This is the bottom of the dependency stack.

SECTIONS
────────
    1. MARKET DATA       Candle, CandleSnapshot
    2. GEOMETRY          equilibrium_price, retracement_pct, zone_for_leg
    3. SWING TYPES       SwingCompare, SwingType
    4. FRACTAL NOUNS     FractalNode, SwingPair, FractalResult,
                         CompressedSwing, FullFractalResult
    5. LEG NOUNS         CandidateLeg
    6. CONSOLIDATION     WickEvent, CloseEvent, ConsolidationRecord,
                         ConsolidationEvent

PAIR IDENTITY
─────────────
A swing pair has two identities:

    pair_index:
        Its temporary position in the current pairs list.
        Example: 0, 1, 2.

        This is useful for debugging traversal, but it can change after
        a rolling Window slides and older swings leave the list.

    pair_id:
        Its stable identity based on actual source swing candles.

        Example:
            XAUUSDm:15m:22-26

        Meaning:
            start swing candle index = 22
            end swing candle index   = 26

Use pair_id for durable logs, records, events, decisions, and debugging.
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


@dataclass(frozen=True)
class CandleSnapshot:
    """
    Immutable compact copy of one closed Candle.

    Use this in an event or a long-lived tracker record when the source
    candle may later leave the rolling Window.

    Example:
        idx=22 unix=1735689600
        O=95.00 H=100.00 L=92.00 C=96.00
    """

    index: int
    unix_time: int
    open: float
    high: float
    low: float
    close: float
    tick_volume: int

    @classmethod
    def from_candle(cls, candle: Candle) -> "CandleSnapshot":
        """Create a durable snapshot from a normal Candle."""
        return cls(
            index=candle.index,
            unix_time=candle.unix_time,
            open=candle.open,
            high=candle.high,
            low=candle.low,
            close=candle.close,
            tick_volume=candle.tick_volume,
        )

    def describe(self) -> str:
        """Human-readable OHLC description."""
        return (
            f"idx={self.index} unix={self.unix_time} "
            f"O={self.open:.5f} H={self.high:.5f} "
            f"L={self.low:.5f} C={self.close:.5f} "
            f"volume={self.tick_volume}"
        )


# ═══════════════════════════════════════════════════════════════════
# 2. GEOMETRY — pure helpers, no state
# ═══════════════════════════════════════════════════════════════════

def equilibrium_price(start: float, end: float) -> float:
    """The 50% midpoint of a leg from `start` to `end`."""
    return (start + end) / 2.0


def retracement_pct(price: float, a_price: float, b_price: float) -> float:
    """
    Retracement percentage r.

    A = 100% end (origin), B = 0% end (extreme).
    r = 0 at B, r = 1 at A. Works for both up and down legs.
    """
    span = a_price - b_price
    if span == 0:
        return 0.5
    return (price - b_price) / span


def zone_for_leg(price: float, a_price: float, b_price: float) -> str:
    """
    Classify price into one of five zones relative to the leg A → B.

        beyond_b      r < 0
        discount      0 ≤ r < 0.49
        equilibrium   0.49 ≤ r ≤ 0.51
        premium       0.51 < r ≤ 1.0
        beyond_a      r > 1.0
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
SwingType = Literal["swing_high", "swing_low"]


# ═══════════════════════════════════════════════════════════════════
# 4. FRACTAL NOUNS
# ═══════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class FractalNode:
    """One confirmed swing point, with optional structure labels."""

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
    def node_id(self) -> str:
        """
        Stable human-readable identity for this exact swing.

        Example:
            XAUUSDm:15m:swing_high:22
        """
        return (
            f"{self.symbol}:{self.timeframe}:"
            f"{self.swing_type}:{self.index}"
        )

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

    def describe(self) -> str:
        """
        Human-readable swing detail.

        Example:
            swing_high idx=22 unix=1735689600
            price=100.00000 compare=HH
        """
        return (
            f"{self.swing_type} "
            f"idx={self.index} "
            f"unix={self.unix_time} "
            f"price={self.price:.5f} "
            f"compare={self.compare}"
        )


@dataclass(frozen=True)
class SwingPair:
    """
    Two adjacent opposite-type swings.

    Swing pairs are normally created from compressed swings, so they form
    a clean alternating sequence:

        swing_low → swing_high → swing_low → swing_high

    `start` and `end` preserve real chronological order.

    `low_node` and `high_node` normalize the pair into range boundaries.
    """

    start: FractalNode
    end: FractalNode

    def __post_init__(self) -> None:
        """
        Ensure a direct SwingPair construction is structurally valid.

        pair_swings() already creates valid pairs, but these checks prevent
        an accidental invalid pair from being created elsewhere.
        """
        if self.start.symbol != self.end.symbol:
            raise ValueError(
                "SwingPair start and end must have the same symbol"
            )

        if self.start.timeframe != self.end.timeframe:
            raise ValueError(
                "SwingPair start and end must have the same timeframe"
            )

        if self.start.index >= self.end.index:
            raise ValueError(
                "SwingPair start index must be before end index"
            )

        if self.start.swing_type == self.end.swing_type:
            raise ValueError(
                "SwingPair requires opposite swing types"
            )

    # ── Stable identity ──────────────────────────────────────────
    @property
    def key(self) -> tuple[str, str, int, int]:
        """
        Stable programmatic identity.

        Example:
            ("XAUUSDm", "15m", 22, 26)
        """
        return (
            self.symbol,
            self.timeframe,
            self.start.index,
            self.end.index,
        )

    @property
    def pair_id(self) -> str:
        """
        Stable human-readable pair identity.

        Example:
            XAUUSDm:15m:22-26
        """
        return (
            f"{self.symbol}:{self.timeframe}:"
            f"{self.start.index}-{self.end.index}"
        )

    @property
    def pair_order(self) -> str:
        """
        Actual chronological order of this pair.

        Example:
            swing_high -> swing_low
        """
        return f"{self.start.swing_type} -> {self.end.swing_type}"

    # ── Movement / duration ──────────────────────────────────────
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

    # ── Normalized range values ──────────────────────────────────
    @property
    def low_node(self) -> FractalNode:
        return (
            self.start
            if self.start.swing_type == "swing_low"
            else self.end
        )

    @property
    def high_node(self) -> FractalNode:
        return (
            self.start
            if self.start.swing_type == "swing_high"
            else self.end
        )

    @property
    def range_low(self) -> float:
        return self.low_node.price

    @property
    def range_high(self) -> float:
        return self.high_node.price

    @property
    def range_width(self) -> float:
        return self.range_high - self.range_low

    # ── Anchor: latest confirmed swing in this pair ──────────────
    @property
    def anchor_node(self) -> FractalNode:
        """
        The latest confirmed swing in this ordered pair.

        Consolidation candle counting begins only after this swing.
        """
        return self.end

    @property
    def anchor_index(self) -> int:
        return self.anchor_node.index

    @property
    def anchor_unix(self) -> int:
        return self.anchor_node.unix_time

    # ── Human-readable debugging ─────────────────────────────────
    def describe(self) -> str:
        """
        Complete readable pair summary.

        Example:
            pair=XAUUSDm:15m:22-26
            order=swing_high -> swing_low
            start=(swing_high idx=22 unix=... price=100.00000 compare=HH)
            end=(swing_low idx=26 unix=... price=50.00000 compare=LL)
            range=[50.00000..100.00000]
            width=50.00000
            anchor=(idx=26 unix=...)
        """
        return (
            f"pair={self.pair_id} "
            f"order={self.pair_order} "
            f"start=({self.start.describe()}) "
            f"end=({self.end.describe()}) "
            f"range=[{self.range_low:.5f}..{self.range_high:.5f}] "
            f"width={self.range_width:.5f} "
            f"anchor=(idx={self.anchor_index} unix={self.anchor_unix})"
        )


@dataclass(frozen=True)
class FractalResult:
    """Complete basic fractal output for one analysis call."""

    nodes: list[FractalNode]
    pairs: list[SwingPair]

    @property
    def highs(self) -> list[FractalNode]:
        return [
            node
            for node in self.nodes
            if node.swing_type == "swing_high"
        ]

    @property
    def lows(self) -> list[FractalNode]:
        return [
            node
            for node in self.nodes
            if node.swing_type == "swing_low"
        ]

    @property
    def valid_extremes(self) -> list[FractalNode]:
        return [
            node
            for node in self.nodes
            if node.is_valid_extreme
        ]

    @property
    def last_high(self) -> Optional[FractalNode]:
        for node in reversed(self.nodes):
            if node.swing_type == "swing_high":
                return node
        return None

    @property
    def last_low(self) -> Optional[FractalNode]:
        for node in reversed(self.nodes):
            if node.swing_type == "swing_low":
                return node
        return None

    @property
    def last_pair(self) -> Optional[SwingPair]:
        return self.pairs[-1] if self.pairs else None

    def summary(self) -> str:
        highs = sum(
            1
            for node in self.nodes
            if node.swing_type == "swing_high"
        )
        lows = sum(
            1
            for node in self.nodes
            if node.swing_type == "swing_low"
        )
        valid = sum(
            1
            for node in self.nodes
            if node.is_valid_extreme
        )

        return (
            f"nodes={len(self.nodes)} "
            f"(H={highs} L={lows} valid={valid}) "
            f"pairs={len(self.pairs)}"
        )

    def recent_pairs(self, n: int = 5) -> list[SwingPair]:
        return self.pairs[-n:] if self.pairs else []


@dataclass(frozen=True)
class CompressedSwing:
    """
    A swing after collapsing a same-type adjacency run to one extreme.

    Example:

        raw:
            high(100), low(80), low(75), high(95)

        compressed:
            high(100), low(75), high(95)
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
    """All views produced by the fractal pipeline for one Window snapshot."""

    nodes: list[FractalNode]
    labeled: list[FractalNode]
    compressed: list[CompressedSwing]
    pairs: list[SwingPair]

    def summary(self) -> str:
        return (
            f"raw={len(self.nodes)} "
            f"labeled={len(self.labeled)} "
            f"compressed={len(self.compressed)} "
            f"pairs={len(self.pairs)}"
        )


# ═══════════════════════════════════════════════════════════════════
# 5. LEG NOUNS
# ═══════════════════════════════════════════════════════════════════

@dataclass
class CandidateLeg:
    """A leg being tracked. Mutable because its end can extend."""

    symbol: str
    tf: str
    direction: str
    start_price: float
    start_unix: int
    end_price: float
    end_unix: int
    started_at_unix: int

    confirmed_at_price: float | None = None
    confirmed_at_unix: int | None = None
    pending_classification: bool = False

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

        return max(
            0,
            (self.end_unix - self.start_unix) // bar_seconds,
        )


# ═══════════════════════════════════════════════════════════════════
# 6. CONSOLIDATION NOUNS
# ═══════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class WickEvent:
    """A candle body stayed inside, but its wick crossed the range."""

    index: int
    unix: int
    side: str
    bar_high: float
    bar_low: float
    overshoot_above: float
    overshoot_below: float


@dataclass(frozen=True)
class CloseEvent:
    """A candle closed outside the consolidation range."""

    index: int
    unix: int
    close: float
    side: str
    overshoot: float
    run_count: int


@dataclass(frozen=True)
class ConsolidationRecord:
    """
    State and event history for one accepted SwingPair.

    Existing fields such as `pair_index` and `pair_label` remain for
    compatibility. New code should prefer `pair_id`, because it identifies
    the exact source swing candles even after a rolling Window slides.
    """

    symbol: str
    tf: str

    # Existing traversal/list fields.
    pair_index: int
    pair_label: str

    # Range box.
    range_low: float
    range_high: float
    range_pips: float

    # Normalized low/high source swings.
    low_swing_index: int
    low_swing_unix: int
    low_swing_price: float
    high_swing_index: int
    high_swing_unix: int
    high_swing_price: float

    # Latest swing in pair; counting starts after this.
    anchor_index: int
    anchor_unix: int

    # First post-anchor candle at which candidate tracking began.
    start_index: int
    start_unix: int

    # ── New stable pair/source details ─────────────────────────
    #
    # Defaults preserve compatibility until consolidation.py is updated
    # to populate these fields from SwingPair.
    pair_id: str = ""
    pair_order: str = ""

    pair_start_index: int = -1
    pair_start_unix: int = 0
    pair_start_price: float = 0.0
    pair_start_type: str = ""

    pair_end_index: int = -1
    pair_end_unix: int = 0
    pair_end_price: float = 0.0
    pair_end_type: str = ""

    # Optional full OHLC copies captured while source candles remain visible.
    pair_start_candle: Optional[CandleSnapshot] = None
    pair_end_candle: Optional[CandleSnapshot] = None

    # ── Lifecycle state ────────────────────────────────────────
    state: str = "candidate"
    candles_inside: int = 0
    wick_out_count: int = 0
    candles_outside_run: int = 0
    outside_run_side: Optional[str] = None
    equilibrium_touches: int = 0
    bars_since_start: int = 0

    # ── Latest price position ──────────────────────────────────
    last_price: float = 0.0
    position: float = 0.5
    zone: str = "equilibrium"

    # ── Side-event history ─────────────────────────────────────
    wick_events: tuple[WickEvent, ...] = ()
    close_events: tuple[CloseEvent, ...] = ()

    # ── Terminal result ────────────────────────────────────────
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
        """Compact human-readable consolidation summary."""
        pair_identity = (
            self.pair_id
            or self.pair_label
            or f"pair_position={self.pair_index}"
        )

        text = (
            f"pair={pair_identity} "
            f"order={self.pair_order or 'unknown'} "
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

    def describe_pair_debug(self) -> str:
        """
        Multi-line exact pair detail for human debugging.

        Full candle details appear only after consolidation.py captures
        `pair_start_candle` and `pair_end_candle`.
        """
        lines = [
            f"pair_id      : {self.pair_id or self.pair_label}",
            f"pair_order   : {self.pair_order or 'unknown'}",
            (
                "pair_start   : "
                f"{self.pair_start_type or 'unknown'} "
                f"idx={self.pair_start_index} "
                f"unix={self.pair_start_unix} "
                f"price={self.pair_start_price:.5f}"
            ),
            (
                "pair_end     : "
                f"{self.pair_end_type or 'unknown'} "
                f"idx={self.pair_end_index} "
                f"unix={self.pair_end_unix} "
                f"price={self.pair_end_price:.5f}"
            ),
            (
                "range        : "
                f"{self.range_low:.5f} → {self.range_high:.5f} "
                f"({self.range_pips:.2f}p)"
            ),
            (
                "anchor       : "
                f"idx={self.anchor_index} unix={self.anchor_unix}"
            ),
        ]

        if self.pair_start_candle is not None:
            lines.append(
                f"start candle : {self.pair_start_candle.describe()}"
            )

        if self.pair_end_candle is not None:
            lines.append(
                f"end candle   : {self.pair_end_candle.describe()}"
            )

        return "\n".join(lines)


@dataclass(frozen=True)
class ConsolidationEvent:
    """
    Pure output of ConsolidationTracker.on_bar().

    kind:
        pair_checked | started | formed | failed | exited

    record:
        Present for started / formed / failed / exited.
        None for pair_checked because rejected pairs never become active
        consolidation candidates.
    """

    kind: str
    at_index: int
    at_unix: int

    # Present for lifecycle events.
    record: Optional[ConsolidationRecord] = None

    # Existing traversal/list fields.
    pair_index: int = -1
    pair_label: str = ""

    # New stable pair/source details for pair_checked events.
    pair_id: str = ""
    pair_order: str = ""

    pair_start_index: Optional[int] = None
    pair_start_unix: Optional[int] = None
    pair_start_price: Optional[float] = None
    pair_start_type: Optional[str] = None

    pair_end_index: Optional[int] = None
    pair_end_unix: Optional[int] = None
    pair_end_price: Optional[float] = None
    pair_end_type: Optional[str] = None

    pair_start_candle: Optional[CandleSnapshot] = None
    pair_end_candle: Optional[CandleSnapshot] = None

    # Range/screening data.
    range_low: Optional[float] = None
    range_high: Optional[float] = None
    range_pips: Optional[float] = None
    anchor_index: Optional[int] = None
    anchor_unix: Optional[int] = None
    check_result: Optional[str] = None
    reason: Optional[str] = None

    def describe(self) -> str:
        """Readable one-line event description."""
        if self.kind == "pair_checked":
            pair_identity = (
                self.pair_id
                or self.pair_label
                or f"pair_position={self.pair_index}"
            )

            range_text = (
                f"[{self.range_low:.2f}..{self.range_high:.2f}]"
                if self.range_low is not None and self.range_high is not None
                else "[unknown]"
            )

            pips_text = (
                f"{self.range_pips:.1f}p"
                if self.range_pips is not None
                else "unknown"
            )

            return (
                f"pair_checked pair={pair_identity} "
                f"order={self.pair_order or 'unknown'} "
                f"range={range_text} size={pips_text} "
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
        """Flat event data suitable for a DataFrame, CSV, or JSONL log."""
        record = self.record

        return {
            "event_kind": self.kind,
            "event_index": self.at_index,
            "event_unix": self.at_unix,

            # Pair identity.
            "pair_index": record.pair_index if record else self.pair_index,
            "pair_label": record.pair_label if record else self.pair_label,
            "pair_id": record.pair_id if record else self.pair_id,
            "pair_order": record.pair_order if record else self.pair_order,

            # Exact source swings.
            "pair_start_index": (
                record.pair_start_index
                if record
                else self.pair_start_index
            ),
            "pair_start_unix": (
                record.pair_start_unix
                if record
                else self.pair_start_unix
            ),
            "pair_start_price": (
                record.pair_start_price
                if record
                else self.pair_start_price
            ),
            "pair_start_type": (
                record.pair_start_type
                if record
                else self.pair_start_type
            ),

            "pair_end_index": (
                record.pair_end_index
                if record
                else self.pair_end_index
            ),
            "pair_end_unix": (
                record.pair_end_unix
                if record
                else self.pair_end_unix
            ),
            "pair_end_price": (
                record.pair_end_price
                if record
                else self.pair_end_price
            ),
            "pair_end_type": (
                record.pair_end_type
                if record
                else self.pair_end_type
            ),

            # Range.
            "range_low": record.range_low if record else self.range_low,
            "range_high": record.range_high if record else self.range_high,
            "range_pips": record.range_pips if record else self.range_pips,
            "anchor_index": (
                record.anchor_index
                if record
                else self.anchor_index
            ),
            "anchor_unix": (
                record.anchor_unix
                if record
                else self.anchor_unix
            ),

            # Pair screening.
            "pair_check_result": self.check_result,
            "event_reason": self.reason,

            # Consolidation lifecycle.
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

            # Terminal outcome.
            "exit_index": record.exit_index if record else None,
            "exit_unix": record.exit_unix if record else None,
            "exit_price": record.exit_price if record else None,
            "exit_direction": record.exit_direction if record else None,
            "fail_reason": record.fail_reason if record else None,
        }


__all__ = [
    # Market data
    "Candle",
    "CandleSnapshot",

    # Geometry
    "equilibrium_price",
    "retracement_pct",
    "zone_for_leg",

    # Swing types
    "SwingCompare",
    "SwingType",

    # Fractal structures
    "FractalNode",
    "SwingPair",
    "FractalResult",
    "CompressedSwing",
    "FullFractalResult",

    # Leg structures
    "CandidateLeg",

    # Consolidation structures
    "WickEvent",
    "CloseEvent",
    "ConsolidationRecord",
    "ConsolidationEvent",
]
