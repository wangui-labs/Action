# src/logic/fractals.py
"""
Fractal foundation — swing detection, structure labeling, compression,
leg tracking, live equilibrium projection, and event emission.

Three layers:

    PURE FUNCTIONS (no state, no events):
        detect_nodes(candles)          → list[FractalNode]
        label_structure(nodes)         → list[FractalNode]
        collapse_structure(nodes)      → list[CompressedSwing]
        pair_swings(nodes)             → list[SwingPair]
        analyze(candles)               → FractalResult         (backward compat)
        analyze_full(candles)          → FullFractalResult     (new pipeline)

    STATEFUL TRACKERS (subscribe to BarClosed, emit events):
        FractalDetector                → Tier 1 + Tier 2 events
        LegTracker                     → Tier 3 events + projection updates

    PRINTER:
        FractalPrinter                 → FULL-style debug log

Events emitted:
    Tier 1: FirstSwingDetected, SwingHighConfirmed, SwingLowConfirmed
    Tier 2: CompressedSwingFormed, CompressedSwingRetired
    Tier 3: CandidateLegStarted, CandidateLegExtended,
            EquilibriumProjectionUpdated, LegConfirmed

The EquilibriumProjectionUpdated event fires every time the candidate leg
extends to a new extreme, carrying the new equilibrium (the level price
must retrace to in order to confirm the leg). Downstream consumers can
plot this as a live, moving target.

Every event carries a trace_id equal to the originating BarClosed trace_id,
so the full cascade of any bar is auditable end-to-end.

Guards on LegTracker:
    • leg_size must be > 0 to confirm (no zero-size legs)
    • end_unix must be > start_unix (no inverted legs)
    • candidate seeding requires current bar unix > pivot unix

Logging: DEBUG on logger "src.logic.fractals" when verbose=True.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Literal, Optional, Sequence, TYPE_CHECKING

from src.data_structures import Candle

if TYPE_CHECKING:
    from src.analysis.events import EventBus, Event


log = logging.getLogger(__name__)


SwingCompare = Literal["HH", "HL", "LH", "LL", "first"]
SwingType    = Literal["swing_high", "swing_low"]


# ═══════════════════════════════════════════════════════════════════
# GEOMETRY HELPERS
# ═══════════════════════════════════════════════════════════════════

def equilibrium_price(start: float, end: float) -> float:
    """
    The 50% midpoint of a leg from `start` to `end`.

    This is the level used to confirm a leg: when price retraces past
    this level (in the opposite direction of the leg), the leg is
    confirmed and a new leg begins.
    """
    return (start + end) / 2.0


# ═══════════════════════════════════════════════════════════════════
# OUTPUT 1 — FractalNode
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


# ═══════════════════════════════════════════════════════════════════
# OUTPUT 2 — SwingPair
# ═══════════════════════════════════════════════════════════════════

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

    @property
    def anchor_node(self) -> FractalNode:
        """The later of the two swing nodes."""
        return self.start if self.start.index >= self.end.index else self.end
    
    @property
    def anchor_index(self) -> int:
        """Candle index after which range candle counting may begin."""
        return self.anchor_node.index
    
    @property
    def anchor_unix(self) -> int:
        """Time of the later swing node."""
        return self.anchor_node.unix_time


# ═══════════════════════════════════════════════════════════════════
# OUTPUT 3 — FractalResult (backward compat)
# ═══════════════════════════════════════════════════════════════════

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


# ═══════════════════════════════════════════════════════════════════
# OUTPUT 4 — CompressedSwing
# ═══════════════════════════════════════════════════════════════════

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


# ═══════════════════════════════════════════════════════════════════
# OUTPUT 5 — FullFractalResult
# ═══════════════════════════════════════════════════════════════════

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
# OUTPUT 6 — CandidateLeg (mutable)
# ═══════════════════════════════════════════════════════════════════

@dataclass
class CandidateLeg:
    """
    A leg being tracked. Mutable — end_price/end_unix extend when
    price makes a new extreme in the leg's direction.

    Uses unix_time (not index) for start/end positions.
    """
    symbol: str
    tf: str
    direction: str          # "down" or "up"
    start_price: float
    start_unix: int
    end_price: float
    end_unix: int
    started_at_unix: int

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

    def snapshot(self) -> dict:
        """Frozen dict snapshot — safe to publish on the bus."""
        return {
            "symbol":          self.symbol,
            "tf":              self.tf,
            "direction":       self.direction,
            "start_price":     self.start_price,
            "start_unix":      self.start_unix,
            "end_price":       self.end_price,
            "end_unix":        self.end_unix,
            "equilibrium":     self.equilibrium,
            "leg_size":        self.leg_size,
            "duration_bars":   self.duration_bars,
            "started_at_unix": self.started_at_unix,
        }


# ═══════════════════════════════════════════════════════════════════
# OUTPUT 7 — LegConfirmed (frozen event payload)
# ═══════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class LegConfirmed:
    """A leg confirmed by 50% retrace. The unit of structure downstream."""
    symbol: str
    tf: str
    direction: str
    start_price: float
    end_price: float
    start_unix: int
    end_unix: int
    confirmed_at_price: float
    confirmed_at_unix: int
    equilibrium: float
    leg_size: float
    duration_bars: int
    confirmation_bars: int
    started_at_unix: int
    trace_id: str


# ═══════════════════════════════════════════════════════════════════
# LOG FORMATTERS
# ═══════════════════════════════════════════════════════════════════

def _fc(c: Candle) -> str:
    return (f"idx={c.index} O={c.open:.2f} H={c.high:.2f} "
            f"L={c.low:.2f} C={c.close:.2f}")

def _fn(n: FractalNode) -> str:
    return f"idx={n.index} {n.swing_type.upper()} @{n.price:.2f}"


# ═══════════════════════════════════════════════════════════════════
# PURE 1 — detect_nodes
# ═══════════════════════════════════════════════════════════════════

def detect_nodes(candles: Sequence[Candle], *, verbose: bool = True) -> list[FractalNode]:
    candles = list(candles)
    if len(candles) < 3:
        if verbose:
            log.debug("DETECT_NODES skipped — len=%d < 3", len(candles))
        return []

    symbol = candles[0].symbol
    tf     = candles[0].timeframe

    nodes: list[FractalNode] = []
    for i in range(1, len(candles) - 1):
        c, cl, cr = candles[i], candles[i - 1], candles[i + 1]

        if c.high > cl.high and c.high > cr.high:
            if verbose:
                log.debug(
                    "FRACTAL_DETECTED %s %s type=SWING_HIGH idx=%d price=%.2f "
                    "|| LEFT[%s] CENTER[%s] RIGHT[%s]",
                    symbol, tf, c.index, c.high,
                    _fc(cl), _fc(c), _fc(cr),
                )
            nodes.append(FractalNode(
                index=c.index, price=c.high, swing_type="swing_high",
                symbol=c.symbol, timeframe=c.timeframe,
                unix_time=c.unix_time, ny_time=c.ny_time,
            ))
        elif c.low < cl.low and c.low < cr.low:
            if verbose:
                log.debug(
                    "FRACTAL_DETECTED %s %s type=SWING_LOW idx=%d price=%.2f "
                    "|| LEFT[%s] CENTER[%s] RIGHT[%s]",
                    symbol, tf, c.index, c.low,
                    _fc(cl), _fc(c), _fc(cr),
                )
            nodes.append(FractalNode(
                index=c.index, price=c.low, swing_type="swing_low",
                symbol=c.symbol, timeframe=c.timeframe,
                unix_time=c.unix_time, ny_time=c.ny_time,
            ))

    if verbose:
        log.debug(
            "DETECT_NODES %s %s input=%d bars -> %d nodes "
            "(evaluated range=[1..%d]; last bar idx=%d NOT evaluated)",
            symbol, tf, len(candles), len(nodes),
            len(candles) - 2, candles[-1].index,
        )
    return nodes


# ═══════════════════════════════════════════════════════════════════
# PURE 2 — label_structure
# ═══════════════════════════════════════════════════════════════════

def label_structure(nodes: Sequence[FractalNode], *, verbose: bool = True) -> list[FractalNode]:
    nodes = list(nodes)
    if not nodes:
        if verbose:
            log.debug("LABEL_STRUCTURE skipped — 0 nodes")
        return []

    symbol = nodes[0].symbol
    tf     = nodes[0].timeframe

    out: list[FractalNode] = []
    prev_same: dict[SwingType, Optional[FractalNode]] = {
        "swing_high": None, "swing_low": None,
    }
    last_of_type: dict[SwingType, Optional[FractalNode]] = {
        "swing_high": None, "swing_low": None,
    }

    for node in nodes:
        prev = prev_same[node.swing_type]

        if prev is None:
            labeled = replace(node, compare="first",
                              reference_index=None, between_index=None)
        else:
            if node.swing_type == "swing_high":
                label: SwingCompare = "HH" if node.price > prev.price else "LH"
            else:
                label = "HL" if node.price > prev.price else "LL"

            opposite: SwingType = (
                "swing_low" if node.swing_type == "swing_high"
                else "swing_high"
            )
            cand = last_of_type[opposite]
            between = (
                cand.index
                if cand is not None and cand.index > prev.index
                else None
            )

            labeled = replace(
                node, compare=label,
                reference_index=prev.index,
                between_index=between,
            )

        out.append(labeled)
        prev_same[node.swing_type] = labeled
        last_of_type[node.swing_type] = labeled

    if verbose:
        log.debug(
            "LABEL_STRUCTURE %s %s input=%d -> HH=%d HL=%d LH=%d LL=%d first=%d",
            symbol, tf, len(nodes),
            sum(1 for n in out if n.compare == "HH"),
            sum(1 for n in out if n.compare == "HL"),
            sum(1 for n in out if n.compare == "LH"),
            sum(1 for n in out if n.compare == "LL"),
            sum(1 for n in out if n.compare == "first"),
        )
    return out


# ═══════════════════════════════════════════════════════════════════
# PURE 3 — collapse_structure
# ═══════════════════════════════════════════════════════════════════

def collapse_structure(
    nodes: Sequence[FractalNode], *, verbose: bool = True,
) -> list[CompressedSwing]:
    """
    Collapse same-type adjacency runs to their extreme.
    Output is strictly alternating.
    """
    nodes = list(nodes)
    if not nodes:
        if verbose:
            log.debug("COLLAPSE_STRUCTURE skipped — 0 nodes")
        return []

    symbol = nodes[0].symbol
    tf     = nodes[0].timeframe

    out: list[CompressedSwing] = []
    run_type:  SwingType | None = None
    run_nodes: list[FractalNode] = []

    def flush_run():
        nonlocal run_type, run_nodes
        if not run_nodes:
            return
        if run_type == "swing_high":
            winner = max(run_nodes, key=lambda n: n.price)
        else:
            winner = min(run_nodes, key=lambda n: n.price)
        out.append(CompressedSwing(
            index=winner.index,
            price=winner.price,
            swing_type=winner.swing_type,
            compare=winner.compare,
            reference_index=winner.reference_index,
            symbol=winner.symbol,
            timeframe=winner.timeframe,
            unix_time=winner.unix_time,
            ny_time=winner.ny_time,
            collapsed_from=tuple(n.index for n in run_nodes),
        ))
        run_nodes = []

    for node in nodes:
        if node.swing_type != run_type:
            flush_run()
            run_type = node.swing_type
        run_nodes.append(node)
    flush_run()

    if verbose:
        log.debug(
            "COLLAPSE_STRUCTURE %s %s input=%d -> %d compressed",
            symbol, tf, len(nodes), len(out),
        )
    return out


# ═══════════════════════════════════════════════════════════════════
# PURE 4 — pair_swings
# ═══════════════════════════════════════════════════════════════════

def pair_swings(nodes: Sequence, *, verbose: bool = True) -> list[SwingPair]:
    """Pair adjacent opposite-type swings."""
    nodes = list(nodes)
    if len(nodes) < 2:
        if verbose:
            log.debug("PAIR_SWINGS skipped — len=%d < 2", len(nodes))
        return []

    symbol = getattr(nodes[0], "symbol", "?")
    tf     = getattr(nodes[0], "timeframe", "?")

    pairs: list[SwingPair] = []
    for i in range(len(nodes) - 1):
        a, b = nodes[i], nodes[i + 1]
        if a.swing_type != b.swing_type:
            p = SwingPair(start=_as_fractal_node(a), end=_as_fractal_node(b))
            pairs.append(p)

    if verbose:
        log.debug(
            "PAIR_SWINGS %s %s input=%d -> %d pairs",
            symbol, tf, len(nodes), len(pairs),
        )
    return pairs


def _as_fractal_node(obj) -> FractalNode:
    """Convert a CompressedSwing (or return a FractalNode unchanged)."""
    if isinstance(obj, FractalNode):
        return obj
    return FractalNode(
        index=obj.index, price=obj.price, swing_type=obj.swing_type,
        symbol=obj.symbol, timeframe=obj.timeframe,
        unix_time=obj.unix_time, ny_time=obj.ny_time,
        compare=obj.compare, reference_index=obj.reference_index,
        between_index=None,
    )


# ═══════════════════════════════════════════════════════════════════
# PURE 5 — analyze (backward compat)
# ═══════════════════════════════════════════════════════════════════

def analyze(candles: Sequence[Candle], *, verbose: bool = True) -> FractalResult:
    raw     = detect_nodes(candles, verbose=verbose)
    labeled = label_structure(raw, verbose=verbose)
    pairs   = pair_swings(labeled, verbose=verbose)
    return FractalResult(nodes=labeled, pairs=pairs)


# ═══════════════════════════════════════════════════════════════════
# PURE 6 — analyze_full
# ═══════════════════════════════════════════════════════════════════

def analyze_full(candles: Sequence[Candle], *, verbose: bool = True) -> FullFractalResult:
    """Full pipeline: detect → label → collapse → pair (on compressed)."""
    raw        = detect_nodes(candles, verbose=verbose)
    labeled    = label_structure(raw, verbose=verbose)
    compressed = collapse_structure(labeled, verbose=verbose)
    pairs      = pair_swings(compressed, verbose=verbose)
    return FullFractalResult(
        nodes=raw, labeled=labeled,
        compressed=compressed, pairs=pairs,
    )


# ═══════════════════════════════════════════════════════════════════
# STATEFUL 1 — FractalDetector (Tier 1 + Tier 2)
# ═══════════════════════════════════════════════════════════════════

class FractalDetector:
    """Subscribes to BarClosed. Emits Tier 1 + Tier 2 events."""

    def __init__(self, symbol: str, tf: str, bus: "EventBus", windows: dict):
        self.symbol  = symbol
        self.tf      = tf
        self.bus     = bus
        self.windows = windows

        self._seen_nodes:     set[tuple[int, str]] = set()
        self._last_compressed: list[CompressedSwing] = []
        self._max_seen_index: int = -1

    def install(self) -> None:
        self.bus.subscribe("BarClosed", self._on_bar)

    def _on_bar(self, ev: "Event") -> None:
        if ev.symbol != self.symbol or ev.tf != self.tf:
            return

        window = self.windows.get((self.symbol, self.tf))
        if window is None:
            return

        bars = window.bars()
        if len(bars) < 3:
            return

        result = analyze_full(bars, verbose=False)

        for node in result.labeled:
            if node.index > self._max_seen_index:
                self._max_seen_index = node.index
            sig = (node.index, node.swing_type)
            if sig in self._seen_nodes:
                continue
            self._seen_nodes.add(sig)
            kind = self._tier1_kind(node)
            self._publish(kind, ev, node)

        self._emit_compressed_diff(result.compressed, ev)

    @staticmethod
    def _tier1_kind(node: FractalNode) -> str:
        if node.compare == "first":
            return "FirstSwingDetected"
        if node.swing_type == "swing_high":
            return "SwingHighConfirmed"
        return "SwingLowConfirmed"

    def _emit_compressed_diff(
        self, current: list[CompressedSwing], ev: "Event",
    ) -> None:
        last_by_key = {(cs.index, cs.swing_type): cs for cs in self._last_compressed}
        curr_by_key = {(cs.index, cs.swing_type): cs for cs in current}

        for cs in current:
            key = (cs.index, cs.swing_type)
            prev = last_by_key.get(key)
            if prev is None or prev.price != cs.price:
                self._publish("CompressedSwingFormed", ev, cs)

        for key, prev in last_by_key.items():
            if key not in curr_by_key:
                self._publish("CompressedSwingRetired", ev, prev)

        self._last_compressed = list(current)

    def _publish(self, kind: str, ev: "Event", payload) -> None:
        from src.analysis.events import Event
        self.bus.publish(Event(
            kind=kind, symbol=self.symbol, tf=self.tf,
            unix=ev.unix, payload=payload, trace_id=ev.trace_id,
        ))


# ═══════════════════════════════════════════════════════════════════
# STATEFUL 2 — LegTracker (Tier 3 + EquilibriumProjectionUpdated)
# ═══════════════════════════════════════════════════════════════════

class LegTracker:
    """
    Subscribes to BarClosed. Tracks one candidate leg per (symbol, tf).
    Emits Tier 3 events on state transitions.

    Events:
        CandidateLegStarted          — new leg begins
        CandidateLegExtended         — leg endpoint moved to new extreme
        EquilibriumProjectionUpdated — equilibrium moved (retrace target shifted)
        LegConfirmed                 — price retraced 50%, leg is over

    State machine:
        No candidate → wait for first compressed swing
        Candidate(down) → extend on new low, confirm on price > equilibrium
        Candidate(up)   → extend on new high, confirm on price < equilibrium

    Guards:
        • leg_size must be > 0 to confirm (no zero-size legs)
        • extension requires candle unix > current end unix
        • seeding requires candle unix > pivot unix
    """

    def __init__(self, symbol: str, tf: str, bus: "EventBus", windows: dict):
        self.symbol  = symbol
        self.tf      = tf
        self.bus     = bus
        self.windows = windows
        self.current: CandidateLeg | None = None

    def install(self) -> None:
        self.bus.subscribe("BarClosed", self._on_bar)

    def _on_bar(self, ev: "Event") -> None:
        if ev.symbol != self.symbol or ev.tf != self.tf:
            return

        window = self.windows.get((self.symbol, self.tf))
        if window is None:
            return

        bars = window.bars()
        if len(bars) < 3:
            return

        candle = ev.payload
        price  = candle.close
        unix   = candle.unix_time

        # ── no candidate → seed from first compressed swing ────
        if self.current is None:
            compressed = collapse_structure(
                label_structure(detect_nodes(bars, verbose=False),
                                verbose=False),
                verbose=False,
            )
            if not compressed:
                return
            first = compressed[0]
            if unix <= first.unix_time:
                return
            self._start_leg(
                direction="down" if first.swing_type == "swing_high" else "up",
                start_price=first.price,
                start_unix=first.unix_time,
                started_at_unix=first.unix_time,
                ev=ev,
            )
            return

        # ── active candidate: extend or confirm ────────────────
        if self.current.direction == "down":
            if price < self.current.end_price:
                self._extend_leg(price, unix, ev)
            elif price > self.current.equilibrium:
                if self.current.leg_size > 0:
                    self._confirm_leg(price, unix, ev)
        else:  # up
            if price > self.current.end_price:
                self._extend_leg(price, unix, ev)
            elif price < self.current.equilibrium:
                if self.current.leg_size > 0:
                    self._confirm_leg(price, unix, ev)

    # ── transitions ──────────────────────────────────────────
    def _start_leg(
        self, *, direction: str, start_price: float, start_unix: int,
        started_at_unix: int, ev: "Event",
    ) -> None:
        self.current = CandidateLeg(
            symbol=self.symbol, tf=self.tf, direction=direction,
            start_price=start_price, start_unix=start_unix,
            end_price=start_price, end_unix=start_unix,
            started_at_unix=started_at_unix,
        )
        self._publish("CandidateLegStarted", ev, self.current.snapshot())

    def _extend_leg(self, price: float, unix: int, ev: "Event") -> None:
        # GUARD: only extend if this bar is strictly AFTER the current end
        if unix <= self.current.end_unix:
            return

        old_eq = self.current.equilibrium

        self.current.end_price = price
        self.current.end_unix  = unix
        self._publish("CandidateLegExtended", ev, self.current.snapshot())

        # ── Projection event: equilibrium moved ────────────────
        new_eq = self.current.equilibrium
        if new_eq != old_eq:
            self._publish_projection(old_eq, new_eq, price, unix, ev)

    def _publish_projection(
        self, old_eq: float, new_eq: float, price: float,
        unix: int, ev: "Event",
    ) -> None:
        leg = self.current
        # Direction of retracement that would confirm the leg:
        #   up leg  → price retraces DOWN to eq
        #   down leg → price retraces UP to eq
        retrace_direction = "down" if leg.direction == "up" else "up"

        self._publish("EquilibriumProjectionUpdated", ev, {
            "symbol":            self.symbol,
            "tf":                self.tf,
            "direction":         leg.direction,
            "start_price":       leg.start_price,
            "end_price":         leg.end_price,
            "current_price":     price,
            "leg_size":          leg.leg_size,
            "old_equilibrium":   old_eq,
            "equilibrium":       new_eq,
            "retrace_direction": retrace_direction,
            "distance_to_eq":    abs(price - new_eq),
            "distance_pct":      abs(price - new_eq) / leg.leg_size if leg.leg_size > 0 else 0.0,
            "leg_unix_start":    leg.start_unix,
            "leg_unix_end":      leg.end_unix,
        })

    def _confirm_leg(self, price: float, unix: int, ev: "Event") -> None:
        leg = self.current
        # GUARD: leg must have moved
        if leg.leg_size <= 0:
            return
        confirmed = LegConfirmed(
            symbol=self.symbol, tf=self.tf, direction=leg.direction,
            start_price=leg.start_price, end_price=leg.end_price,
            start_unix=leg.start_unix, end_unix=leg.end_unix,
            confirmed_at_price=price, confirmed_at_unix=unix,
            equilibrium=leg.equilibrium,
            leg_size=leg.leg_size, duration_bars=leg.duration_bars,
            confirmation_bars=self._bar_distance(leg.end_unix, unix),
            started_at_unix=leg.started_at_unix,
            
            trace_id=ev.trace_id,
        )
        self._publish("LegConfirmed", ev, confirmed)

        # Start opposite leg from the confirmed end
        opp = "up" if leg.direction == "down" else "down"
        self._start_leg(
            direction=opp,
            start_price=leg.end_price,
            start_unix=leg.end_unix,
            started_at_unix=unix,
            ev=ev,
        )

    def _bar_distance(self, unix_a: int, unix_b: int) -> int:
        from src.pipeline.settings import TF_MINUTES
        bar_seconds = TF_MINUTES[self.tf] * 60
        if bar_seconds <= 0:
            return 0
        return max(0, (unix_b - unix_a) // bar_seconds)

    # ── plumbing ─────────────────────────────────────────────
    def _publish(self, kind: str, ev: "Event", payload) -> None:
        from src.analysis.events import Event
        self.bus.publish(Event(
            kind=kind, symbol=self.symbol, tf=self.tf,
            unix=ev.unix, payload=payload, trace_id=ev.trace_id,
        ))


# ═══════════════════════════════════════════════════════════════════
# PRINTER — FULL style
# ═══════════════════════════════════════════════════════════════════

class FractalPrinter:
    """
    FULL-style debug output. Subscribes to every fractal event and
    writes a complete multi-line record to logger "src.logic.fractals.print".

    max_per_kind:
        If provided, caps printed events per (symbol, tf, kind). None = unlimited.
    """

    def __init__(self, bus: "EventBus", *, max_per_kind: int | None = None):
        self.bus = bus
        self.max_per_kind = max_per_kind
        self._counts: dict[tuple[str, str, str], int] = {}
        self._log = logging.getLogger("src.logic.fractals.print")
        for kind in (
            "FirstSwingDetected", "SwingHighConfirmed", "SwingLowConfirmed",
            "CompressedSwingFormed", "CompressedSwingRetired",
            "CandidateLegStarted", "CandidateLegExtended",
            "EquilibriumProjectionUpdated", "LegConfirmed",
        ):
            bus.subscribe(kind, self._on_event)

    def _on_event(self, ev: "Event") -> None:
        if self.max_per_kind is not None:
            key = (ev.symbol, ev.tf, ev.kind)
            count = self._counts.get(key, 0)
            if count >= self.max_per_kind:
                return
            self._counts[key] = count + 1

        lines: list[str] = []
        lines.append(f"─── {ev.kind}  {ev.symbol} {ev.tf}  unix={ev.unix}  "
                     f"trace={ev.trace_id}")

        if ev.kind in ("FirstSwingDetected", "SwingHighConfirmed", "SwingLowConfirmed"):
            n: FractalNode = ev.payload
            lines.append(f"  index         : {n.index}")
            lines.append(f"  swing_type    : {n.swing_type}")
            lines.append(f"  price         : {n.price:.5f}")
            lines.append(f"  compare       : {n.compare}")
            lines.append(f"  reference_idx : {n.reference_index}")
            lines.append(f"  between_idx   : {n.between_index}")
            lines.append(f"  is_valid      : {n.is_valid_extreme}")
            lines.append(f"  ny_time       : {n.ny_time.isoformat()}")

        elif ev.kind in ("CompressedSwingFormed", "CompressedSwingRetired"):
            cs: CompressedSwing = ev.payload
            lines.append(f"  index         : {cs.index}")
            lines.append(f"  swing_type    : {cs.swing_type}")
            lines.append(f"  price         : {cs.price:.5f}")
            lines.append(f"  compare       : {cs.compare}")
            lines.append(f"  reference_idx : {cs.reference_index}")
            lines.append(f"  collapsed_from: {cs.collapsed_from}")
            lines.append(f"  ny_time       : {cs.ny_time.isoformat()}")

        elif ev.kind == "CandidateLegStarted":
            p = ev.payload
            lines.append(f"  direction     : {p['direction']}")
            lines.append(f"  start_price   : {p['start_price']:.5f}")
            lines.append(f"  start_unix    : {p['start_unix']}")
            lines.append(f"  equilibrium   : {p['equilibrium']:.5f}  (initial)")

        elif ev.kind == "CandidateLegExtended":
            p = ev.payload
            lines.append(f"  direction     : {p['direction']}")
            lines.append(f"  start_price   : {p['start_price']:.5f}  (unix {p['start_unix']})")
            lines.append(f"  end_price     : {p['end_price']:.5f}  (unix {p['end_unix']})  ← extended")
            lines.append(f"  equilibrium   : {p['equilibrium']:.5f}")
            lines.append(f"  leg_size      : {p['leg_size']:.5f}")
            lines.append(f"  duration_bars : {p['duration_bars']}")

        elif ev.kind == "EquilibriumProjectionUpdated":
            p = ev.payload
            arrow = "↓" if p["direction"] == "up" else "↑"
            lines.append(f"  leg direction : {p['direction']}")
            lines.append(f"  leg range     : {p['start_price']:.5f} → {p['end_price']:.5f}  "
                         f"(size {p['leg_size']:.5f})")
            lines.append(f"  current price : {p['current_price']:.5f}")
            lines.append(f"  old eq        : {p['old_equilibrium']:.5f}")
            lines.append(f"  NEW eq        : {p['equilibrium']:.5f}   ← live projection")
            lines.append(f"  retrace dir   : {p['retrace_direction']} {arrow}  "
                         f"(price must retrace {p['retrace_direction']} to {p['equilibrium']:.5f})")
            lines.append(f"  distance to eq: {p['distance_to_eq']:.5f}  "
                         f"({p['distance_pct']*100:.2f}% of leg)")

        elif ev.kind == "LegConfirmed":
            p: LegConfirmed = ev.payload
            lines.append(f"  direction        : {p.direction}")
            lines.append(f"  start_price      : {p.start_price:.5f}  (unix {p.start_unix})")
            lines.append(f"  end_price        : {p.end_price:.5f}  (unix {p.end_unix})")
            lines.append(f"  equilibrium      : {p.equilibrium:.5f}")
            lines.append(f"  confirmed_at     : {p.confirmed_at_price:.5f}  (unix {p.confirmed_at_unix})")
            lines.append(f"  leg_size         : {p.leg_size:.5f}")
            lines.append(f"  duration_bars    : {p.duration_bars}")
            lines.append(f"  confirmation_bars: {p.confirmation_bars}")
            lines.append(f"  started_at_unix  : {p.started_at_unix}")
            lines.append(f"  confirmed_at_unix: {p.confirmed_at_unix}")

        self._log.info("\n".join(lines))


# ═══════════════════════════════════════════════════════════════════
# PUBLIC API
# ═══════════════════════════════════════════════════════════════════

__all__ = [
    # Types
    "FractalNode", "SwingPair", "FractalResult",
    "CompressedSwing", "FullFractalResult",
    "CandidateLeg", "LegConfirmed",
    "SwingCompare", "SwingType",
    # Helpers
    "equilibrium_price",
    # Pure functions
    "detect_nodes", "label_structure", "collapse_structure",
    "pair_swings", "analyze", "analyze_full",
    # Stateful trackers
    "FractalDetector", "LegTracker",
    # Printer
    "FractalPrinter",
]
