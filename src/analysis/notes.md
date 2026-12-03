# src/analysis/analysis.py
"""
Analysis — the ONE place that applies data from all logic primitives.

SECTIONS
──────────────────────────────────────────────────────────────
  1.  DATA ACCESS       — fetch bars from windows
  2.  FRACTAL           — fractal structure (logic/fractals)
  3.  CONSOLIDATION     — detect_from_pairs (logic/consolidation)
  4.  MA                — multi-TF trend measurement (logic/m_average)
  5.  CANDIDATES        — collect signal candidates per bar
  6.  COOLDOWN          — rate-limit setups per symbol+tf
  7.  SCORING           — MA confluence gate
  8.  EMIT              — build Setup and deliver to sink

Pipeline order:
  DATA → FRACTAL → CONSOLIDATION → MA → CANDIDATES → COOLDOWN → SCORE → EMIT

No flow files. Direct path from logic → analysis → sink.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Protocol

from src.data_structures.structures import Candle
from src.pipeline.access import MarketData
from src.pipeline.window import Window

from src.logic.fractals import analyze as fractal_analyze, FractalResult
from src.logic.consolidation import (
    detect_from_pairs,
    ConsolidationRecord,
    ALLOWED_TFS,
    MIN_SWING_PIPS,
)
from src.logic.m_average import measure as ma_measure, MATrendSnapshot

log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════
# CONTRACTS — dataclasses and protocols
# ═══════════════════════════════════════════════════════════════════
@dataclass(frozen=True, slots=True)
class TFSwingRange:
    """Per-TF fractal snapshot."""
    tf: str
    bars: list
    nodes: list
    pairs: list
    last_high_price: Optional[float] = None
    last_high_index: Optional[int] = None
    last_low_price: Optional[float] = None
    last_low_index: Optional[int] = None
    last_pair_amplitude: Optional[float] = None
    swing_count: int = 0
    pair_count: int = 0
    valid_extremes: int = 0


@dataclass(frozen=True, slots=True)
class FractalSnapshot:
    """All TFs' fractal structure at one instant."""
    symbol: str
    as_of_unix: int
    per_tf: dict[str, TFSwingRange]

    def total_swings(self) -> int:
        return sum(r.swing_count for r in self.per_tf.values())

    def total_pairs(self) -> int:
        return sum(r.pair_count for r in self.per_tf.values())


@dataclass(frozen=True, slots=True)
class Setup:
    """What Analysis produces. What the sink consumes."""
    symbol: str
    tf: str
    kind: str                    # "consolidation_exit" | ...
    side: str                    # "BUY" | "SELL"
    entry_price: float
    quality: float               # 0.0–1.0
    trend_direction: str         # MA snapshot direction at emit time
    trend_confidence: float
    trend_held_min: float
    signals: tuple[str, ...]
    reason: str
    unix: int

    def is_actionable(self, min_quality: float = 0.5) -> bool:
        return self.side in ("BUY", "SELL") and self.quality >= min_quality


class SetupSink(Protocol):
    """Anything with on_setup(setup) can be a sink."""
    def on_setup(self, setup: Setup) -> None: ...


# ═══════════════════════════════════════════════════════════════════
# Analysis — the applicator
# ═══════════════════════════════════════════════════════════════════
class Analysis:
    """Per-bar analysis. Direct path from logic primitives."""

    MIN_QUALITY = 0.5
    COOLDOWN_BARS = {"15m": 8, "4h": 2}
    FRACTAL_TFS = ("1m", "5m", "15m", "1h", "4h", "D")

    def __init__(
        self,
        md: MarketData,
        windows: dict[tuple[str, str], Window],
        *,
        sink: Optional[SetupSink] = None,
        pip_size: float = 0.1,
    ):
        self.md = md
        self.windows = windows
        self.sink = sink
        self.pip_size = pip_size

        # ── only state we keep: cooldown tracking ───────────────
        self._last_setup_bar: dict[tuple[str, str], int] = {}

    # ── public ───────────────────────────────────────────────────
    def on_bar(self, symbol: str, tf: str, candle: Candle) -> None:
        if tf not in ALLOWED_TFS:
            return
        w = self.windows.get((symbol, tf))
        if w is None or len(w) < 20:
            return
        self._evaluate(symbol, tf, candle, w)

    def window(self, symbol: str, tf: str) -> Optional[Window]:
        return self.windows.get((symbol, tf))

    # ══════════════════════════════════════════════════════════════
    # PIPELINE — what runs per bar close
    # ══════════════════════════════════════════════════════════════
    def _evaluate(self, symbol: str, tf: str, candle: Candle,
                  w: Window) -> None:
        # ── SECTION 1: DATA ACCESS ──────────────────────────────
        bars = w.bars()
        if not bars:
            return

        # ── SECTION 2: FRACTAL ──────────────────────────────────
        fractal: FractalResult = fractal_analyze(bars)
        # count of pairs that will pass the min-swing filter
        min_pips = MIN_SWING_PIPS.get(tf, 60.0)
        above_min = sum(
            1 for p in fractal.pairs
            if (p.range_width / self.pip_size) >= min_pips
        )
        log.info(
            "FRACTAL  %-8s %-3s  %s  above_min=%d",
            symbol, tf, fractal.summary(), above_min,
        )

        # ── SECTION 3: CONSOLIDATION ────────────────────────────
        cons_records: list[ConsolidationRecord] = detect_from_pairs(
            bars,
            fractal.pairs,
            tf=tf,
            pip_size=self.pip_size,
            min_swing_pips=MIN_SWING_PIPS,
        )
        if cons_records:
            log.info(
                "CONSOL  %-8s %-3s  qualified=%d",
                symbol, tf, len(cons_records),
            )

        # ── SECTION 4: MA (multi-TF trend measurement) ─────────
        ma_snap: Optional[MATrendSnapshot] = ma_measure(
            self.windows, symbol,
        )
        if ma_snap:
            log.info("MA  %s  %s", symbol, ma_snap.reason)

        # ── SECTION 5: CANDIDATES ───────────────────────────────
        candidates = self._collect_candidates(
            cons_records, fractal, candle,
        )
        if not candidates:
            return

        # ── SECTION 6: COOLDOWN ─────────────────────────────────
        if not self._cooldown_ok(symbol, tf, candle):
            return

        # ── SECTION 7-8: SCORE + EMIT ───────────────────────────
        for kind, side, entry, signals in candidates:
            quality = self._score_candidate(kind, side, ma_snap)
            if quality < self.MIN_QUALITY:
                continue
            self._emit_setup(
                symbol=symbol, tf=tf, kind=kind, side=side,
                entry=entry, quality=quality, ma_snap=ma_snap,
                signals=signals, candle=candle,
            )

    # ══════════════════════════════════════════════════════════════
    # SECTION 5 (detail) — candidate collection
    # ══════════════════════════════════════════════════════════════
    def _collect_candidates(
        self,
        cons_records: list[ConsolidationRecord],
        fractal: FractalResult,
        candle: Candle,
    ) -> list[tuple[str, str, float, tuple[str, ...]]]:
        """Gather all signals firing on this bar."""
        out: list[tuple[str, str, float, tuple[str, ...]]] = []

        # consolidation exits on this bar
        for rec in cons_records:
            if not rec.has_exit or rec.exit_index != candle.index:
                continue
            side = "BUY" if rec.exit_direction == "up" else "SELL"
            entry = rec.exit_close_price or candle.close
            out.append(
                ("consolidation_exit", side, entry, ("consolidation",)),
            )

        # future: streak_break, MSS, etc. add one block each
        return out

    # ══════════════════════════════════════════════════════════════
    # SECTION 7 (detail) — scoring against MA snapshot
    # ══════════════════════════════════════════════════════════════
    def _score_candidate(
        self, kind: str, side: str,
        ma_snap: Optional[MATrendSnapshot],
    ) -> float:
        # no MA data → weak
        if ma_snap is None:
            return 0.3
        # weak MA agreement → weak
        if ma_snap.confidence < 0.4:
            return 0.2

        # aligned with aggregate MA direction
        if ma_snap.aligned_with(side):
            base = 0.6 + 0.4 * ma_snap.confidence
            if self._htf_agrees(ma_snap, side):
                base = min(base + 0.1, 1.0)
            return base

        # counter-trend — only on fresh cross
        if 0 <= ma_snap.minutes_since_cross < 240:
            return 0.5 + 0.2 * ma_snap.confidence
        return 0.1

    def _htf_agrees(self, ma_snap: MATrendSnapshot, side: str) -> bool:
        """True if 1h and 4h both agree with the candidate side."""
        want = 1 if side == "BUY" else -1
        for tf in ("1h", "4h"):
            d = ma_snap.per_tf_direction(tf)
            if d != 0 and d != want:
                return False
        return True

    # ══════════════════════════════════════════════════════════════
    # SECTION 6 (detail) — cooldown
    # ══════════════════════════════════════════════════════════════
    def _cooldown_ok(self, symbol: str, tf: str, candle: Candle) -> bool:
        key = (symbol, tf)
        last = self._last_setup_bar.get(key)
        required = self.COOLDOWN_BARS.get(tf, 4)
        return last is None or (candle.index - last) >= required

    # ══════════════════════════════════════════════════════════════
    # SECTION 8 (detail) — emit
    # ══════════════════════════════════════════════════════════════
    def _emit_setup(
        self, *, symbol: str, tf: str, kind: str, side: str,
        entry: float, quality: float,
        ma_snap: Optional[MATrendSnapshot],
        signals: tuple[str, ...], candle: Candle,
    ) -> None:
        self._last_setup_bar[(symbol, tf)] = candle.index

        setup = Setup(
            symbol=symbol, tf=tf, kind=kind, side=side,
            entry_price=float(entry), quality=float(quality),
            trend_direction=ma_snap.direction if ma_snap else "unknown",
            trend_confidence=ma_snap.confidence if ma_snap else 0.0,
            trend_held_min=ma_snap.minutes_in_direction if ma_snap else 0.0,
            signals=signals,
            reason=self._build_reason(kind, side, ma_snap, signals),
            unix=candle.unix_time,
        )
        log.info(
            "SETUP  %-8s %-3s  kind=%-18s side=%-4s  price=%.3f  "
            "q=%.2f  trend=%s/%.2f  signals=%s",
            symbol, tf, kind, side, entry, quality,
            setup.trend_direction, setup.trend_confidence,
            ",".join(signals),
        )
        if self.sink is not None:
            try:
                self.sink.on_setup(setup)
            except Exception:
                log.exception("sink.on_setup failed for %s", setup)

    @staticmethod
    def _build_reason(kind: str, side: str,
                      ma_snap: Optional[MATrendSnapshot],
                      signals: tuple[str, ...]) -> str:
        parts = [f"{kind}:{side}", f"signals={','.join(signals)}"]
        if ma_snap:
            parts.append(f"trend={ma_snap.direction}@{ma_snap.confidence:.2f}")
        return " | ".join(parts)

    # ══════════════════════════════════════════════════════════════
    # CROSS-TF FRACTAL SNAPSHOT — for downstream scoring context
    # ══════════════════════════════════════════════════════════════
    def fractal_structure(self, symbol: str) -> FractalSnapshot:
        """Run fractal_analyze across all FRACTAL_TFS for `symbol`."""
        per_tf: dict[str, TFSwingRange] = {}
        as_of = 0

        for tf in self.FRACTAL_TFS:
            w = self.windows.get((symbol, tf))
            if w is None or len(w) < 3:
                continue
            bars = w.bars()

            # one-line fractal call
            fract = fractal_analyze(bars)

            if bars:
                as_of = max(as_of, int(getattr(bars[-1], "unix_time", 0)))

            lh, ll, lp = fract.last_high, fract.last_low, fract.last_pair
            per_tf[tf] = TFSwingRange(
                tf=tf, bars=bars, nodes=fract.nodes, pairs=fract.pairs,
                last_high_price=lh.price if lh else None,
                last_high_index=lh.index if lh else None,
                last_low_price=ll.price if ll else None,
                last_low_index=ll.index if ll else None,
                last_pair_amplitude=lp.price_amplitude if lp else None,
                swing_count=len(fract.nodes),
                pair_count=len(fract.pairs),
                valid_extremes=len(fract.valid_extremes),
            )

        return FractalSnapshot(symbol=symbol, as_of_unix=as_of, per_tf=per_tf)


__all__ = [
    "Analysis", "Setup", "SetupSink",
    "FractalSnapshot", "TFSwingRange",
]