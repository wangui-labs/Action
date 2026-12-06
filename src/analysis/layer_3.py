# src/analysis/flow_3.py
"""
Flow 3 — multi-timeframe trend measurement.

Pure measurement. Given a windows dict and a symbol, produces one
TrendState that says:
  - what direction the trend is (aggregated across TFs, weighted)
  - how confident (agreement score)
  - how long it's been in this direction (in minutes)
  - the most recent fast/slow cross across all TFs
  - per-TF breakdown

No signals. No Setups. No orders. Just the market state.
The caller (analysis.py) decides what to do with it.

    from src.analysis.flow_3 import Flow3, measure

    state = measure(layer.windows, "XAUUSDm")
    if state and state.direction == "bearish" and state.confidence >= 0.7:
        ...
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from src.logic.m_average import (
    CrossEvent,
    MAConfig,
    MATrend,
    MATrendConfig,
    ma_cross_events,
    trend as ma_trend,
)

log = logging.getLogger(__name__)


# ── timeframe metadata ─────────────────────────────────────────────
TF_MINUTES: dict[str, int] = {
    "1m":  1,
    "5m":  5,
    "15m": 15,
    "30m": 30,
    "1h":  60,
    "4h":  240,
    "D":   1440,
}

# Default weights: higher TFs dominate the aggregate direction.
# 4h has the most weight because it's the most reliable trend signal
# on XAUUSD, while 1m is nearly noise for trend purposes.
DEFAULT_TF_WEIGHTS: dict[str, float] = {
    "1m":  0.05,
    "5m":  0.10,
    "15m": 0.15,
    "1h":  0.20,
    "4h":  0.30,
    "D":   0.20,
}

# Per-TF MA configuration. 4h and D use shorter slow periods because
# their windows are short (402 and 78 bars), so EMA(200) would leave
# too few usable bars for slope calculation.
DEFAULT_PER_TF_CONFIG: dict[str, MATrendConfig] = {
    "1m":  MATrendConfig(fast=MAConfig(20, "ema"), slow=MAConfig(200, "ema")),
    "5m":  MATrendConfig(fast=MAConfig(20, "ema"), slow=MAConfig(200, "ema")),
    "15m": MATrendConfig(fast=MAConfig(20, "ema"), slow=MAConfig(200, "ema")),
    "1h":  MATrendConfig(fast=MAConfig(20, "ema"), slow=MAConfig(200, "ema")),
    "4h":  MATrendConfig(fast=MAConfig(20, "ema"), slow=MAConfig(100, "ema")),
    "D":   MATrendConfig(fast=MAConfig(10, "ema"), slow=MAConfig(50,  "ema")),
}

# Reference TF used for measuring "duration in direction".
# 15m gives 15-minute resolution — precise enough for
# "trending for 2.3 hours" statements, cheap enough to compute.
REFERENCE_TF = "15m"
REFERENCE_LOOKBACK_BARS = 200     # how far back to look for direction flip

# Minimum gap for a cross to count (5 bps of MA value).
# Filters near-flat crosses that are noise.
DEFAULT_MIN_CROSS_GAP = 0.0005

# Confidence thresholds
CONF_STRONG = 0.70
CONF_WEAK   = 0.40


# ═══════════════════════════════════════════════════════════════════
# Data shapes
# ═══════════════════════════════════════════════════════════════════
@dataclass(frozen=True, slots=True)
class TFState:
    """Per-timeframe trend snapshot."""
    tf: str
    direction: int              # +1 bull, -1 bear, 0 mixed/none
    bias: int                   # price vs slow MA
    cross: int                  # fast vs slow
    slope: float                # fast MA slope (%/bar)
    distance: float             # (close - fast) / fast
    aligned: bool               # cross agrees with slope
    fast_ma: float
    slow_ma: float
    minutes_span: float         # actual time the slow MA covers


@dataclass(frozen=True, slots=True)
class TrendState:
    """Aggregate multi-TF trend snapshot."""
    symbol: str
    as_of_unix: int
    direction: str              # "bullish" | "bearish" | "mixed" | "neutral"
    confidence: float           # 0.0–1.0
    bull_score: float           # weighted bull sum
    bear_score: float           # weighted bear sum
    per_tf: dict[str, TFState]
    minutes_in_direction: float
    last_cross_direction: str   # "bull" | "bear" | "none"
    last_cross_unix: int
    last_cross_tf: str
    minutes_since_cross: float
    reason: str

    def is_strong(self, threshold: float = CONF_STRONG) -> bool:
        return self.direction != "mixed" and self.confidence >= threshold

    def is_weak(self, threshold: float = CONF_WEAK) -> bool:
        return self.confidence < threshold


# ═══════════════════════════════════════════════════════════════════
# Flow3 — the measurement engine
# ═══════════════════════════════════════════════════════════════════
class Flow3:
    """Multi-TF trend measurement. Stateless across calls."""

    def __init__(
        self,
        *,
        per_tf_config: Optional[dict[str, MATrendConfig]] = None,
        tf_weights: Optional[dict[str, float]] = None,
        min_cross_gap: float = DEFAULT_MIN_CROSS_GAP,
        reference_tf: str = REFERENCE_TF,
    ):
        self.cfg = per_tf_config or DEFAULT_PER_TF_CONFIG
        self.weights = tf_weights or DEFAULT_TF_WEIGHTS
        self.min_cross_gap = min_cross_gap
        self.reference_tf = reference_tf

    # ── public ───────────────────────────────────────────────────
    def measure(
        self,
        windows: dict[tuple[str, str], "Window"],
        symbol: str,
    ) -> Optional[TrendState]:
        """
        Produce a TrendState for `symbol` from the available windows.

        Returns None if:
          - no windows available for the symbol
          - not enough bars on the reference TF to compute duration
        """
        per_tf = self._per_tf_states(windows, symbol)
        if not per_tf:
            return None

        bull, bear = self._aggregate_scores(per_tf)
        direction, confidence = self._classify(bull, bear)

        last_cross = self._find_last_cross(windows, symbol)

        duration = self._minutes_in_direction(windows, symbol, direction)
        if duration is None:
            # can't determine duration without reference TF data
            duration = 0.0

        minutes_since_cross = (
            (self._now_unix(windows, symbol) - last_cross[0]) / 60.0
            if last_cross and last_cross[0] > 0 else -1.0
        )

        reason = self._build_reason(
            direction, confidence, per_tf, last_cross, duration,
        )

        return TrendState(
            symbol=symbol,
            as_of_unix=self._now_unix(windows, symbol),
            direction=direction,
            confidence=confidence,
            bull_score=bull,
            bear_score=bear,
            per_tf=per_tf,
            minutes_in_direction=duration,
            last_cross_direction=("bull" if last_cross[2] > 0 else "bear")
                                 if last_cross else "none",
            last_cross_unix=last_cross[0] if last_cross else -1,
            last_cross_tf=last_cross[1] if last_cross else "",
            minutes_since_cross=minutes_since_cross,
            reason=reason,
        )

    # ── per-TF state ─────────────────────────────────────────────
    def _per_tf_states(
        self,
        windows: dict[tuple[str, str], "Window"],
        symbol: str,
    ) -> dict[str, TFState]:
        out: dict[str, TFState] = {}
        for (sym, tf), w in windows.items():
            if sym != symbol:
                continue
            cfg = self.cfg.get(tf)
            if cfg is None:
                continue
            bars = w.bars()
            t: Optional[MATrend] = ma_trend(bars, cfg)
            if t is None:
                log.debug("flow_3: not enough bars for %s %s", symbol, tf)
                continue
            out[tf] = TFState(
                tf=tf,
                direction=t.cross if t.aligned else 0,
                bias=t.bias,
                cross=t.cross,
                slope=t.slope,
                distance=t.distance,
                aligned=t.aligned,
                fast_ma=t.fast_ma,
                slow_ma=t.slow_ma,
                minutes_span=cfg.slow.period * TF_MINUTES.get(tf, 60),
            )
        return out

    # ── aggregate ────────────────────────────────────────────────
    def _aggregate_scores(self, per_tf: dict[str, TFState]) -> tuple[float, float]:
        bull = bear = 0.0
        for tf, s in per_tf.items():
            w = self.weights.get(tf, 0.0)
            if w <= 0:
                continue
            if s.direction > 0:
                bull += w
            elif s.direction < 0:
                bear += w
        return bull, bear

    def _classify(self, bull: float, bear: float) -> tuple[str, float]:
        total = bull + bear
        if total < 0.3:
            return "neutral", 0.0
        if bull > bear * 1.5:
            return "bullish", bull / total
        if bear > bull * 1.5:
            return "bearish", bear / total
        return "mixed", max(bull, bear) / total

    # ── cross lookup ─────────────────────────────────────────────
    def _find_last_cross(
        self,
        windows: dict[tuple[str, str], "Window"],
        symbol: str,
    ) -> Optional[tuple[int, str, int]]:
        """
        Return (unix, tf, direction) of the most recent cross
        across all TFs. direction: +1 bull, -1 bear.
        """
        best: Optional[tuple[int, str, int]] = None
        for (sym, tf), w in windows.items():
            if sym != symbol:
                continue
            cfg = self.cfg.get(tf)
            if cfg is None:
                continue
            events = ma_cross_events(
                w.bars(), cfg, min_gap=self.min_cross_gap,
            )
            if not events:
                continue
            latest = events[-1]     # most recent
            if latest.unix <= 0:
                continue
            if best is None or latest.unix > best[0]:
                best = (latest.unix, tf, latest.direction)
        return best

    # ── duration in direction ────────────────────────────────────
    def _minutes_in_direction(
        self,
        windows: dict[tuple[str, str], "Window"],
        symbol: str,
        current_direction: str,
    ) -> Optional[float]:
        """
        True stateless: walk back through reference-TF candles,
        recompute aggregate direction at each bar, find most recent flip.
        """
        if current_direction in ("neutral", "mixed"):
            return 0.0

        ref_cfg = self.cfg.get(self.reference_tf)
        ref_w = windows.get((symbol, self.reference_tf))
        if ref_cfg is None or ref_w is None:
            return None

        bars = ref_w.bars()
        if len(bars) < ref_cfg.slow.period + 5:
            return None

        # Limit walk-back depth for performance
        lookback = min(REFERENCE_LOOKBACK_BARS, len(bars))
        start = len(bars) - lookback

        # Walk back: at each historical bar, recompute per-TF state
        # (only need the reference TF — cheaper)
        prev_direction = current_direction
        flip_bar_index: Optional[int] = None

        for i in range(len(bars) - 2, start - 1, -1):
            sub_bars = bars[: i + 1]
            t = ma_trend(sub_bars, ref_cfg)
            if t is None:
                continue
            d = "bullish" if t.cross > 0 and t.aligned else \
                "bearish" if t.cross < 0 and t.aligned else "mixed"
            if d != current_direction:
                flip_bar_index = i + 1
                break

        if flip_bar_index is None:
            # direction has held all the way back to lookback window
            oldest = bars[start]
            newest = bars[-1]
            return float((newest.unix_time - oldest.unix_time) / 60.0)

        flip_candle = bars[flip_bar_index]
        newest_candle = bars[-1]
        return float((newest_candle.unix_time - flip_candle.unix_time) / 60.0)

    # ── helpers ──────────────────────────────────────────────────
    def _now_unix(
        self,
        windows: dict[tuple[str, str], "Window"],
        symbol: str,
    ) -> int:
        """Latest candle unix across TFs for this symbol."""
        latest = 0
        for (sym, _tf), w in windows.items():
            if sym != symbol:
                continue
            bars = w.bars()
            if not bars:
                continue
            u = int(getattr(bars[-1], "unix_time", 0))
            if u > latest:
                latest = u
        return latest

    @staticmethod
    def _build_reason(
        direction: str,
        confidence: float,
        per_tf: dict[str, TFState],
        last_cross: Optional[tuple[int, str, int]],
        duration_min: float,
    ) -> str:
        parts = [f"{direction} conf={confidence:.2f}"]
        if duration_min > 0:
            parts.append(f"held {duration_min:.0f}min")
        # top agreeing TFs
        bull_tfs = [tf for tf, s in per_tf.items() if s.direction > 0]
        bear_tfs = [tf for tf, s in per_tf.items() if s.direction < 0]
        if direction == "bullish" and bull_tfs:
            parts.append(f"bull on {','.join(sorted(bull_tfs))}")
        elif direction == "bearish" and bear_tfs:
            parts.append(f"bear on {','.join(sorted(bear_tfs))}")
        if last_cross:
            unix, tf, d = last_cross
            parts.append(f"last cross {tf} {'+' if d > 0 else '-'}")
        return " | ".join(parts)


# ═══════════════════════════════════════════════════════════════════
# Module-level API — stateless
# ═══════════════════════════════════════════════════════════════════
_DEFAULT_FLOW3 = Flow3()


def measure(
    windows: dict[tuple[str, str], "Window"],
    symbol: str,
    *,
    flow: Optional[Flow3] = None,
) -> Optional[TrendState]:
    """One-line stateless API."""
    f = flow or _DEFAULT_FLOW3
    return f.measure(windows, symbol)


__all__ = [
    "Flow3", "TrendState", "TFState",
    "measure",
    "TF_MINUTES", "DEFAULT_TF_WEIGHTS", "DEFAULT_PER_TF_CONFIG",
    "CONF_STRONG", "CONF_WEAK",
]