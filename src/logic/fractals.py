# src/logic/fractals.py
"""
Fractal foundation — swing detection, structure labeling, pairing.

Pure functions. Stateless. Set verbose=False to silence per-event
logging (used by walk-forward drivers that want delta-only output).

Logging: DEBUG on logger "src.logic.fractals" when verbose=True.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Literal, Optional, Sequence

from src.data_structures import Candle


log = logging.getLogger(__name__)


SwingCompare = Literal["HH", "HL", "LH", "LL", "first"]
SwingType    = Literal["swing_high", "swing_low"]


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


# ═══════════════════════════════════════════════════════════════════
# OUTPUT 3 — FractalResult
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
# LOG FORMATTERS
# ═══════════════════════════════════════════════════════════════════
def _fc(c: Candle) -> str:
    return (f"idx={c.index} O={c.open:.2f} H={c.high:.2f} "
            f"L={c.low:.2f} C={c.close:.2f}")

def _fn(n: FractalNode) -> str:
    return f"idx={n.index} {n.swing_type.upper()} @{n.price:.2f}"


# ═══════════════════════════════════════════════════════════════════
# PRIMITIVE 1 — detect_nodes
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
# PRIMITIVE 2 — label_structure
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
            if verbose:
                log.debug(
                    "LABEL %s %s %s -> compare=first (no prior %s)",
                    symbol, tf, _fn(labeled), node.swing_type.upper(),
                )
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

            if verbose:
                cmp_sign = ">" if node.price > prev.price else "<"
                log.debug(
                    "LABEL %s %s %s -> compare=%-5s ref_idx=%d ref_price=%.2f "
                    "(%.2f %s %.2f) intermediate=%s",
                    symbol, tf, _fn(labeled), label,
                    prev.index, prev.price,
                    node.price, cmp_sign, prev.price,
                    f"idx={between}" if between is not None else "NONE",
                )

        out.append(labeled)
        prev_same[node.swing_type] = labeled
        last_of_type[node.swing_type] = labeled

    if verbose:
        log.debug(
            "LABEL_STRUCTURE %s %s input=%d nodes -> HH=%d HL=%d LH=%d LL=%d first=%d",
            symbol, tf, len(nodes),
            sum(1 for n in out if n.compare == "HH"),
            sum(1 for n in out if n.compare == "HL"),
            sum(1 for n in out if n.compare == "LH"),
            sum(1 for n in out if n.compare == "LL"),
            sum(1 for n in out if n.compare == "first"),
        )
    return out


# ═══════════════════════════════════════════════════════════════════
# PRIMITIVE 3 — pair_swings
# ═══════════════════════════════════════════════════════════════════
def pair_swings(nodes: Sequence[FractalNode], *, verbose: bool = True) -> list[SwingPair]:
    nodes = list(nodes)
    if len(nodes) < 2:
        if verbose:
            log.debug("PAIR_SWINGS skipped — len=%d < 2", len(nodes))
        return []

    symbol = nodes[0].symbol
    tf     = nodes[0].timeframe

    pairs: list[SwingPair] = []
    for i in range(len(nodes) - 1):
        a, b = nodes[i], nodes[i + 1]
        if a.swing_type != b.swing_type:
            p = SwingPair(start=a, end=b)
            if verbose:
                log.debug(
                    "PAIR %s %s #%d %s->%s dir=%-4s amp=%.2f dur=%.1fmin "
                    "|| start[%s] end[%s]",
                    symbol, tf, i,
                    a.swing_type.upper(), b.swing_type.upper(),
                    p.direction, p.price_amplitude, p.time_duration_minutes,
                    _fn(a), _fn(b),
                )
            pairs.append(p)
        else:
            if verbose:
                log.debug(
                    "PAIR_SKIP %s %s #%d both=%s (adjacent same-type) || a[%s] b[%s]",
                    symbol, tf, i, a.swing_type.upper(), _fn(a), _fn(b),
                )

    if verbose:
        log.debug(
            "PAIR_SWINGS %s %s input=%d nodes -> %d pairs",
            symbol, tf, len(nodes), len(pairs),
        )
    return pairs


# ═══════════════════════════════════════════════════════════════════
# PUBLIC API
# ═══════════════════════════════════════════════════════════════════
def analyze(candles: Sequence[Candle], *, verbose: bool = True) -> FractalResult:
    raw     = detect_nodes(candles, verbose=verbose)
    labeled = label_structure(raw, verbose=verbose)
    pairs   = pair_swings(labeled, verbose=verbose)
    return FractalResult(nodes=labeled, pairs=pairs)


__all__ = [
    "FractalNode", "SwingPair", "FractalResult",
    "SwingCompare", "SwingType",
    "detect_nodes", "label_structure", "pair_swings", "analyze",
]