# src/logic/fractals.py
"""
Fractal foundation — PURE swing detection, labeling, compression, pairing.

No bus. No printer. No leg logic. No I/O.
Call these functions; they return data.

    detect_nodes(candles)                 → list[FractalNode]
    label_structure(nodes)                → list[FractalNode]
    collapse_structure(nodes)             → list[CompressedSwing]
    pair_swings(nodes)                    → list[SwingPair]
    analyze(candles)                      → FractalResult
    analyze_full(candles)                 → FullFractalResult
    step_fractals(state, result)          → (FractalState, list[payload])
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import Sequence

from src.data_structures import Candle
from src.data_structures.structures import (
    SwingCompare, SwingType,
    FractalNode, SwingPair, FractalResult,
    CompressedSwing, FullFractalResult,
)
from src.analysis.structures import (
    SwingDetectedPayload, CompressedSwingPayload,
)


log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════
# LOG FORMATTERS
# ═══════════════════════════════════════════════════════════════════

def _fc(c: Candle) -> str:
    return (f"idx={c.index} O={c.open:.2f} H={c.high:.2f} "
            f"L={c.low:.2f} C={c.close:.2f}")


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
    prev_same: dict[SwingType, FractalNode | None] = {
        "swing_high": None, "swing_low": None,
    }
    last_of_type: dict[SwingType, FractalNode | None] = {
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
            pairs.append(SwingPair(start=_as_fractal_node(a),
                                   end=_as_fractal_node(b)))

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
# PURE 7 — step_fractals (Tier 1 + Tier 2 reducer)
# ═══════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class FractalState:
    """
    Everything the fractal machine remembers between bars.

    seen_nodes:      (index, swing_type) signatures already emitted
    last_compressed: previous bar's compressed swings (for diffing)
    """
    seen_nodes:      frozenset[tuple[int, str]] = frozenset()
    last_compressed: tuple[CompressedSwing, ...] = ()


def step_fractals(
    state: FractalState,
    result: FullFractalResult,
) -> tuple[FractalState, list]:
    """
    Pure. Given the previous fractal state and this bar's analyze_full result,
    return (next_state, payloads) for Tier 1 + Tier 2 events.

    Tier 1: SwingDetectedPayload for newly seen labeled nodes.
    Tier 2: CompressedSwingPayload for formed/updated compressed swings,
            and again for retired ones.
    """
    events: list = []
    seen = set(state.seen_nodes)

    # Tier 1 — newly seen labeled nodes
    for node in result.labeled:
        sig = (node.index, node.swing_type)
        if sig in seen:
            continue
        seen.add(sig)
        events.append(SwingDetectedPayload(
            index=node.index,
            price=node.price,
            swing_type=node.swing_type,
            compare=node.compare,
            reference_index=node.reference_index,
            between_index=node.between_index,
            is_valid=node.is_valid_extreme,
            unix_time=node.unix_time,
        ))

    # Tier 2 — formed/updated
    last_by_key = {(cs.index, cs.swing_type): cs for cs in state.last_compressed}
    curr_by_key = {(cs.index, cs.swing_type): cs for cs in result.compressed}

    for cs in result.compressed:
        key = (cs.index, cs.swing_type)
        prev = last_by_key.get(key)
        if prev is None or prev.price != cs.price:
            events.append(CompressedSwingPayload(
                index=cs.index,
                price=cs.price,
                swing_type=cs.swing_type,
                compare=cs.compare,
                reference_index=cs.reference_index,
                collapsed_from=cs.collapsed_from,
                unix_time=cs.unix_time,
            ))

    # Tier 2 — retired
    for key, prev in last_by_key.items():
        if key not in curr_by_key:
            events.append(CompressedSwingPayload(
                index=prev.index,
                price=prev.price,
                swing_type=prev.swing_type,
                compare=prev.compare,
                reference_index=prev.reference_index,
                collapsed_from=prev.collapsed_from,
                unix_time=prev.unix_time,
            ))

    return FractalState(
        seen_nodes=frozenset(seen),
        last_compressed=tuple(result.compressed),
    ), events


__all__ = [
    "detect_nodes", "label_structure", "collapse_structure",
    "pair_swings", "analyze", "analyze_full",
    "FractalState", "step_fractals",
]
