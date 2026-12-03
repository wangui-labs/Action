# src/logic/fvg.py
"""
Fair Value Gap (FVG) detection + decay.

THE API (one call from analysis.py):
    from src.logic.fvg import measure
    snap = measure(windows, symbol)

Definition (wick-based, ICT-standard):
    Bullish FVG at index i  ⇔  low[i]  > high[i-2]
        void = (high[i-2], low[i])         — unfilled space *below* price
    Bearish FVG at index i  ⇔  high[i] < low[i-2]
        void = (high[i],    low[i-2])      — unfilled space *above* price

Status (monitored forward from formation, using bars i+1 … last):
    open     — price has not entered the void
    tested   — price entered but did not traverse the full void
    filled   — price traversed the full void  → dropped from snapshot

Decay (dropped from snapshot, not marked):
    AGE      — formed more than MAX_AGE_DAYS wall-clock days ago
    DISTANCE — current price moved more than DIST_K × ATR away from void mid
    FILLED   — status == "filled"

Split (what the decision reads):
    above       — open FVGs with bottom > current_price   (resistance void)
    below       — open FVGs with top    < current_price   (support void)
    straddling  — open FVGs containing current_price      (price is in the void)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from src.data_structures.structures import Candle


# ── tunables ───────────────────────────────────────────────────────
MAX_AGE_DAYS   = 20.0     # wall-clock decay — user-specified
DIST_K         = 3.0      # distance decay: |px − mid| > DIST_K × ATR
ATR_PERIOD     = 14
MIN_BARS       = 3        # need at least 3 bars to form any FVG
DEFAULT_TFS    = ("1m", "5m", "15m", "1h", "4h", "D")

SECONDS_PER_DAY = 86_400.0


# ── output shapes ──────────────────────────────────────────────────
@dataclass(frozen=True, slots=True)
class FVG:
    tf:           str
    direction:    int       # +1 bullish, −1 bearish
    top:          float     # upper edge of the void
    bottom:       float     # lower edge of the void
    formed_index: int       # index of candle i (third of the triplet)
    formed_unix:  int
    status:       str       # "open" | "tested"
    age_bars:     int
    fill_pct:     float     # 0.0 untouched → 1.0 fully filled

    @property
    def mid(self) -> float:
        return (self.top + self.bottom) / 2.0

    @property
    def size(self) -> float:
        return self.top - self.bottom

    @property
    def is_bull(self) -> bool:
        return self.direction > 0

    def to_dict(self) -> dict:
        return {
            "tf": self.tf, "dir": self.direction,
            "top": round(self.top, 5), "bottom": round(self.bottom, 5),
            "mid": round(self.mid, 5), "size": round(self.size, 5),
            "status": self.status, "age_bars": self.age_bars,
            "fill_pct": round(self.fill_pct, 3),
            "formed_unix": self.formed_unix,
        }


@dataclass(frozen=True, slots=True)
class FVGSnapshot:
    symbol:        str
    as_of_unix:    int
    current_price: float
    per_tf:        dict[str, list[FVG]]     # tf → open FVGs, sorted by distance
    above:         list[FVG]                # bottom > current_price
    below:         list[FVG]                # top    < current_price
    straddling:    list[FVG]                # contains current_price
    nearest_above: Optional[FVG]
    nearest_below: Optional[FVG]

    @property
    def count_open(self) -> int:
        return sum(len(v) for v in self.per_tf.values())

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "as_of": self.as_of_unix,
            "price": round(self.current_price, 5),
            "count_open": self.count_open,
            "nearest_above": self.nearest_above.to_dict() if self.nearest_above else None,
            "nearest_below": self.nearest_below.to_dict() if self.nearest_below else None,
            "per_tf": {tf: [g.to_dict() for g in gs] for tf, gs in self.per_tf.items()},
        }


# ── detection ──────────────────────────────────────────────────────
def _detect_raw(bars: Sequence[Candle]) -> list[tuple[int, int, float, float]]:
    """
    Raw scan — no decay, no status. Returns (formed_index, direction, top, bottom).
    One pass over the window.
    """
    out: list[tuple[int, int, float, float]] = []
    n = len(bars)
    if n < MIN_BARS:
        return out
    for i in range(2, n):
        a, c = bars[i - 2], bars[i]
        # bullish: void between a.high and c.low
        if c.low > a.high:
            out.append((i, +1, float(c.low), float(a.high)))
        # bearish: void between c.high and a.low
        elif c.high < a.low:
            out.append((i, -1, float(a.low), float(c.high)))
    return out


def _atr(bars: Sequence[Candle], period: int = ATR_PERIOD) -> float:
    """Simple ATR over the last `period` bars. Returns 0.0 if insufficient."""
    n = len(bars)
    if n < period + 1:
        return 0.0
    trs = []
    for i in range(n - period, n):
        h, l, pc = bars[i].high, bars[i].low, bars[i - 1].close
        trs.append(max(h - l, abs(h - pc), abs(l - pc)))
    return float(np.mean(trs))


def _monitor(
    bars: Sequence[Candle],
    formed_index: int,
    direction: int,
    top: float,
    bottom: float,
) -> tuple[str, float]:
    """
    Scan bars after formation. Return (status, fill_pct).
        open   : price never entered [bottom, top]
        tested : price entered but did not traverse the whole void
        filled : price traversed the whole void
    `fill_pct` is fraction of void traversed (0.0 → 1.0).
    """
    size = top - bottom
    if size <= 0.0:
        return "filled", 1.0

    max_penetration = 0.0
    for j in range(formed_index + 1, len(bars)):
        b = bars[j]
        if direction > 0:
            # bullish void: price fills it from above going down
            # penetration = how far below `top` price reached, clamped at `bottom`
            penetration = top - max(b.low, bottom)
        else:
            # bearish void: price fills it from below going up
            penetration = min(b.high, top) - bottom
        if penetration > max_penetration:
            max_penetration = penetration
        if max_penetration >= size:
            return "filled", 1.0

    fill_pct = max_penetration / size
    status = "open" if fill_pct <= 0.0 else "tested"
    return status, fill_pct


# ── decay ──────────────────────────────────────────────────────────
def _is_expired(g: FVG, current_unix: int, atr: float,
                current_price: float) -> bool:
    """True if the FVG should be dropped before the snapshot is built."""
    # 1. filled
    if g.status == "filled":
        return True
    # 2. age
    if (current_unix - g.formed_unix) / SECONDS_PER_DAY > MAX_AGE_DAYS:
        return True
    # 3. distance (only if we have a usable ATR)
    if atr > 0.0 and abs(current_price - g.mid) > DIST_K * atr:
        return True
    return False


# ── THE API ────────────────────────────────────────────────────────
def measure(
    windows: dict[tuple[str, str], "Window"],
    symbol: str,
    *,
    tfs: Optional[Sequence[str]] = None,
    max_age_days: float = MAX_AGE_DAYS,
    dist_k: float = DIST_K,
) -> Optional[FVGSnapshot]:
    """
    Build an FVG snapshot across `tfs` (default: all 6).
    Returns None only if no TF has ≥ MIN_BARS bars.
    """
    tfs_tuple = tuple(tfs or DEFAULT_TFS)
    per_tf: dict[str, list[FVG]] = {}
    as_of = 0
    current_price: Optional[float] = None

    for tf in tfs_tuple:
        w = windows.get((symbol, tf))
        if w is None:
            continue
        bars = w.bars()
        if len(bars) < MIN_BARS:
            continue

        last = bars[-1]
        as_of = max(as_of, int(last.unix_time))
        # current_price from the finest TF that has data
        if current_price is None or tf == "1m":
            current_price = float(last.close)

        atr = _atr(bars)
        kept: list[FVG] = []

        for idx, direction, top, bottom in _detect_raw(bars):
            status, fill_pct = _monitor(bars, idx, direction, top, bottom)
            g = FVG(
                tf=tf, direction=direction, top=top, bottom=bottom,
                formed_index=idx,
                formed_unix=int(bars[idx].unix_time),
                status=status,
                age_bars=len(bars) - 1 - idx,
                fill_pct=fill_pct,
            )
            if _is_expired(g, as_of, atr, current_price or g.mid):
                continue
            kept.append(g)

        if kept:
            per_tf[tf] = kept

    if current_price is None:
        return None

    # ── split by side of current price ─────────────────────────────
    above: list[FVG] = []
    below: list[FVG] = []
    straddling: list[FVG] = []

    for gaps in per_tf.values():
        for g in gaps:
            if g.bottom > current_price:
                above.append(g)
            elif g.top < current_price:
                below.append(g)
            else:
                straddling.append(g)

    above.sort(key=lambda g: g.bottom - current_price)       # nearest first
    below.sort(key=lambda g: current_price - g.top)          # nearest first

    nearest_above = above[0] if above else None
    nearest_below = below[0] if below else None

    # sort per_tf lists by distance too, for stable logging
    for tf in per_tf:
        per_tf[tf].sort(
            key=lambda g: abs(g.mid - current_price),
        )

    return FVGSnapshot(
        symbol=symbol,
        as_of_unix=as_of,
        current_price=current_price,
        per_tf=per_tf,
        above=above,
        below=below,
        straddling=straddling,
        nearest_above=nearest_above,
        nearest_below=nearest_below,
    )


__all__ = [
    "FVG", "FVGSnapshot", "measure",
    "MAX_AGE_DAYS", "DIST_K", "ATR_PERIOD",
]