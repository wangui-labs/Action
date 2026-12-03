# src/analysis/flow_0.py
"""
Flow 0 — bar labels + swing structure.

Thin stub. The fractal logic lives in src/logic/fractals.py.
This file just combines:
  - BearBullClassifier  → bar direction / streak / one_sided
  - fractals.analyze    → nodes + pairs (already labeled HH/HL/LH/LL)

    from src.analysis.flow_0 import label_bars
    flow = label_bars(window.bars())

    flow.bars      # list[LabeledBar]
    flow.nodes     # list[FractalNode]
    flow.pairs     # list[SwingPair]
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional, Sequence

from src.data_structures import Candle
from src.logic.bear_bull import BearBull, BearBullClassifier, Direction
from src.logic.fractals import (
    FractalNode, SwingPair, SwingCompare,
    analyze as analyze_fractals,
)

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class LabeledBar:
    candle: Candle
    direction: Direction
    streak: int
    is_one_sided: bool
    swing: Optional[str] = None              # "swing_high" | "swing_low"
    swing_compare: Optional[SwingCompare] = None


@dataclass
class FlowResult:
    bars: list[LabeledBar] = field(default_factory=list)
    nodes: list[FractalNode] = field(default_factory=list)
    pairs: list[SwingPair] = field(default_factory=list)


class Flow0:
    """Bar labels + fractal structure. Stateless."""

    def __init__(self, one_sided_threshold: int = 4):
        self.classifier = BearBullClassifier(
            one_sided_threshold=one_sided_threshold
        )

    def run(self, candles: Sequence[Candle], *,
            log_events: bool = False) -> FlowResult:
        candles = list(candles)
        if not candles:
            return FlowResult()

        # bar direction / streak
        bb_list: list[BearBull] = self.classifier.classify_many(candles)

        # fractal structure — one call
        fract = analyze_fractals(candles)
        swing_by_index = {n.index: n for n in fract.nodes}

        # stitch together
        bars: list[LabeledBar] = []
        for c, bb in zip(candles, bb_list):
            node = swing_by_index.get(c.index)
            bars.append(LabeledBar(
                candle=c,
                direction=bb.direction,
                streak=bb.streak,
                is_one_sided=bb.is_one_sided,
                swing=node.swing_type if node else None,
                swing_compare=node.compare if node else None,
            ))

        if log_events:
            log.info("FLOW0  bars=%d  nodes=%d  pairs=%d",
                     len(bars), len(fract.nodes), len(fract.pairs))

        return FlowResult(bars=bars, nodes=fract.nodes, pairs=fract.pairs)


_DEFAULT_FLOW = Flow0()


def label_bars(candles: Sequence[Candle], *,
               log_events: bool = False) -> FlowResult:
    """One-line API."""
    return _DEFAULT_FLOW.run(candles, log_events=log_events)


__all__ = ["Flow0", "FlowResult", "LabeledBar", "label_bars"]