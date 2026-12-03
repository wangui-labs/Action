# src/pipeline/window.py
"""
Rolling analysis window + per-TF depth configuration.

Two things live here because they're one concept:

    Window          — the bounded rolling buffer (per-instance depth)
    DEPTH_BY_TF     — the one place depth is configured, per TF
    depth_for(tf)   — lookup with DEFAULT_DEPTH fallback
    validate(...)   — fail loud at startup if a depth can't run its TF

Policy (locked in):
    Lower TFs (1m/5m/15m)  → 15 days of bars  (1m capped — see note)
    Higher TFs (1h/4h/D)   → 90 days of bars

    depth must be ≥ analysis.Analysis.MIN_BARS_BY_TF[tf]
    depth must be ≥ slow MA period for that TF + slope lookback + 1

1m note:
    15 days of 1m = 21,600 bars. fvg._detect_raw is O(n²), so 21,600
    bars would hang the pipeline. Capped at 2,000 (~1.4 days), which
    still comfortably covers MA(200), MSS, and the fractal scan.
    Raise the cap once fvg caches raw gaps incrementally.

Usage:
    w = Window(depth=depth_for("4h"))
    w.seed(md.get("XAUUSDm", "4h"))
    w.push(new_candle)

    # or pre-built per-TF:
    windows = {(sym, tf): Window(depth=depth_for(tf))
               for tf in TFS for sym in SYMBOLS}
"""
from __future__ import annotations

from collections import deque

from src.data_structures.structures import Candle


# ═══════════════════════════════════════════════════════════════════
# PER-TF DEPTH CONFIG — the one place depth is configured
# ═══════════════════════════════════════════════════════════════════
DEPTH_BY_TF: dict[str, int] = {
    # ── lower TFs: 15 days of bars ─────────────────────────────
    "1m":  2_000,    # 15d would be 21,600 — capped for FVG cost
    "5m":  4_320,    # 15 × 24 × 12
    "15m": 1_440,    # 15 × 24 × 4

    # ── higher TFs: 3 months of bars ───────────────────────────
    "1h":  2_160,    # 90 × 24
    "4h":    540,    # 90 × 6
    "D":      90,    # 90 × 1
}

DEFAULT_DEPTH = 500   # fallback for any TF not in the dict


def depth_for(tf: str) -> int:
    """Return the configured depth for `tf`, or DEFAULT_DEPTH."""
    return DEPTH_BY_TF.get(tf, DEFAULT_DEPTH)


def validate(min_bars_by_tf: dict[str, int],
             slow_period_by_tf: dict[str, int]) -> None:
    """
    Fail loud at startup if a depth is too small to run a TF.

    Call from main.py once, after importing Analysis and m_average:

        from src.pipeline.window import validate
        from src.analysis.analysis import Analysis
        from src.logic.m_average import DEFAULT_PER_TF_CONFIG
        validate(
            Analysis.MIN_BARS_BY_TF,
            {tf: cfg.slow.period for tf, cfg in DEFAULT_PER_TF_CONFIG.items()},
        )
    """
    for tf, depth in DEPTH_BY_TF.items():
        need = min_bars_by_tf.get(tf, 0)
        if depth < need:
            raise RuntimeError(
                f"depth[{tf}]={depth} < MIN_BARS_BY_TF[{tf}]={need}"
            )
        slow = slow_period_by_tf.get(tf, 0)
        # need slow + slope_lookback(3) + 1 for `trend()` to compute
        if slow and depth < slow + 4:
            raise RuntimeError(
                f"depth[{tf}]={depth} < slow MA period {slow} + lookback (need {slow + 4})"
            )


# ═══════════════════════════════════════════════════════════════════
# ROLLING WINDOW
# ═══════════════════════════════════════════════════════════════════
class Window:
    """Bounded rolling view over a bar stream. Deque handles eviction."""

    def __init__(self, depth: int):
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")
        self._depth = depth
        self._buf: deque[Candle] = deque(maxlen=depth)

    @property
    def depth(self) -> int:
        return self._depth

    def __len__(self) -> int:
        return len(self._buf)

    def __iter__(self):
        return iter(self._buf)

    def __getitem__(self, i):
        return self._buf[i]

    def seed(self, bars: list[Candle]) -> None:
        """Replace the buffer with `bars`, keeping the last `depth`."""
        self._buf = deque(bars, maxlen=self._depth)

    def push(self, candle: Candle) -> None:
        """Append a newly-closed bar. Oldest evicts automatically."""
        if not self._buf or self._buf[-1].unix_time < candle.unix_time:
            self._buf.append(candle)

    def bars(self) -> tuple[Candle, ...]:
        """Immutable view — safe to hand to a pure analyzer."""
        return tuple(self._buf)

    @property
    def last(self) -> Candle | None:
        return self._buf[-1] if self._buf else None

    @property
    def first(self) -> Candle | None:
        return self._buf[0] if self._buf else None

    def is_full(self) -> bool:
        return len(self._buf) == self._depth

    def set_depth(self, depth: int) -> None:
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")
        if depth == self._depth:
            return
        self._depth = depth
        self._buf = deque(self._buf, maxlen=depth)


__all__ = [
    "Window",
    "DEPTH_BY_TF", "DEFAULT_DEPTH", "depth_for", "validate",
]