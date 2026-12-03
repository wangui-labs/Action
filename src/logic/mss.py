# src/logic/mss.py
"""
Market Structure Shift (MSS) — 4-step pattern, price-based.

THE PATTERN (bullish shift, down → up):
    ① swing low  L1
    ② swing high H1   (H1 > L1)
    ③ lower low  L2   (L2 < L1)          ← structure break (LL)
    ④ price CLOSES above H1 (by ≥ min_break_atr × ATR)  → BULLISH MSS

THE PATTERN (bearish shift, up → down):
    ① swing high H1
    ② swing low  L1   (L1 < H1)
    ③ higher high H2  (H2 > H1)          ← structure break (HH)
    ④ price CLOSES below L1 (by ≥ min_break_atr × ATR) → BEARISH MSS

WHY PRICES, NOT LABELS:
    The `compare` field on FractalNode is derived from prices. Reading
    prices directly makes this module independent of the labeling
    logic in fractals.py. If labeling changes, this module still works.

WHY 4 STEPS:
    A single swing break is not a reversal — price breaks swings all the
    time in a trend. A real shift needs:
      (a) structure CONTINUATION (a new LL in a downtrend, or a new HH
          in an uptrend) — proves the existing trend is still going,
      (b) then a BREAK of the opposite swing that preceded that
          continuation — proves the trend is finally failing.

CONFIG:
    min_break_atr = 0.5     break must exceed level by ≥ 0.5 × ATR
    atr_period    = 14      Wilder's ATR period

DEBUG:
    verbose=True (default) logs every step at DEBUG level under
    "src.logic.mss". Set verbose=False to silence.

THE API:
    from src.logic.mss import measure
    snap = measure(bars, fractal_result)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from src.data_structures.structures import Candle
from src.logic.fractals import FractalNode, FractalResult


log = logging.getLogger(__name__)


# ── tunables ───────────────────────────────────────────────────────
DEFAULT_MIN_BREAK_ATR = 0.5
DEFAULT_ATR_PERIOD    = 14


# ── output shapes ──────────────────────────────────────────────────
@dataclass(frozen=True, slots=True)
class StructureShift:
    """
    One confirmed 4-step MSS event.

    trigger_node : the LL (bullish) or HH (bearish) that set up the shift.
                   This is step ③ — the structure continuation.
    broken_node  : the swing high (bullish) or swing low (bearish) that
                   was broken. This is step ② — the prior opposite swing.
    reference_node : the swing low (bullish) or swing high (bearish) that
                     trigger_node broke below (bullish) / above (bearish).
                     This is step ① — proves trigger_node was a real
                     structure continuation.
    """
    direction:          str          # "bullish" | "bearish"
    trigger_node:       FractalNode  # ③ LL (bullish) or HH (bearish)
    broken_node:        FractalNode  # ② swing high (bullish) or swing low (bearish)
    reference_node:     FractalNode  # ① swing low (bullish) or swing high (bearish)
    break_index:        int          # candle.index of the breaking candle
    break_unix:         int
    break_close:        float
    break_distance:     float        # |close − broken.price| in price units
    break_distance_atr: float        # break_distance / ATR at break time
    atr_at_break:       float        # raw ATR at break time
    confirmed:          bool = True

    def to_dict(self) -> dict:
        return {
            "direction": self.direction,
            "trigger_price": round(self.trigger_node.price, 5),
            "trigger_index": self.trigger_node.index,
            "broken_price": round(self.broken_node.price, 5),
            "broken_index": self.broken_node.index,
            "reference_price": round(self.reference_node.price, 5),
            "reference_index": self.reference_node.index,
            "break_index": self.break_index,
            "break_unix": self.break_unix,
            "break_close": round(self.break_close, 5),
            "break_distance": round(self.break_distance, 5),
            "break_distance_atr": round(self.break_distance_atr, 3),
            "confirmed": self.confirmed,
        }


@dataclass(frozen=True, slots=True)
class MSSResult:
    symbol:     str
    tf:         str
    as_of_unix: int
    detected:   bool
    latest:     Optional[StructureShift]
    shifts:     list[StructureShift]
    last_high:  Optional[FractalNode]
    last_low:   Optional[FractalNode]
    minutes_since_break: float = -1.0   # -1 if none

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol, "tf": self.tf,
            "as_of": self.as_of_unix,
            "detected": self.detected,
            "latest": self.latest.to_dict() if self.latest else None,
            "shift_count": len(self.shifts),
            "minutes_since_break": round(self.minutes_since_break, 1),
            "shifts": [s.to_dict() for s in self.shifts],
        }


# ── helpers ────────────────────────────────────────────────────────
def _atr_at(bars: Sequence[Candle], end_pos: int,
            period: int = DEFAULT_ATR_PERIOD) -> float:
    """Wilder's ATR ending at list position `end_pos` (inclusive)."""
    start = end_pos - period + 1
    if start < 1:
        return 0.0
    trs = []
    for i in range(start, end_pos + 1):
        h, l, pc = bars[i].high, bars[i].low, bars[i - 1].close
        trs.append(max(h - l, abs(h - pc), abs(l - pc)))
    return float(np.mean(trs)) if trs else 0.0


def _index_to_pos(bars: Sequence[Candle]) -> dict[int, int]:
    return {int(b.index): pos for pos, b in enumerate(bars)}


def _find_prev_same_type(
    nodes: list[FractalNode],
    start_idx: int,
    swing_type: str,
) -> Optional[FractalNode]:
    """Walk backwards from start_idx to find the most recent node of `swing_type`."""
    for j in range(start_idx - 1, -1, -1):
        if nodes[j].swing_type == swing_type:
            return nodes[j]
    return None


def _find_prev_opposite_before(
    nodes: list[FractalNode],
    start_idx: int,
    opposite_type: str,
    before_index: int,
) -> Optional[FractalNode]:
    """
    Walk backwards from start_idx to find the most recent node of
    `opposite_type` whose .index < before_index.

    This is step ② — the prior opposite swing BEFORE the reference
    swing that the trigger_node broke.
    """
    for j in range(start_idx - 1, -1, -1):
        nd = nodes[j]
        if nd.swing_type == opposite_type and nd.index < before_index:
            return nd
    return None


# ── THE API ────────────────────────────────────────────────────────
def measure(
    bars: Sequence[Candle],
    result: FractalResult,
    *,
    min_break_atr: float = DEFAULT_MIN_BREAK_ATR,
    atr_period: int = DEFAULT_ATR_PERIOD,
    verbose: bool = True,
) -> Optional[MSSResult]:
    """
    Detect the 4-step MSS pattern in `bars` using `result.nodes`.

    Prices, not labels. Every step is logged at DEBUG when verbose=True.
    """
    if not result.nodes or not bars:
        if verbose:
            log.debug("MSS skipped — no nodes or no bars  nodes=%d bars=%d",
                      len(result.nodes), len(bars))
        return None

    nodes = list(result.nodes)   # already sorted by index ascending
    pos_of = _index_to_pos(bars)
    n = len(bars)
    as_of = int(bars[-1].unix_time)
    symbol = bars[-1].symbol
    tf = bars[-1].timeframe

    if verbose:
        log.debug(
            "MSS scan start  %s %s  bars=%d  nodes=%d  min_break_atr=%.2f  atr_period=%d",
            symbol, tf, n, len(nodes), min_break_atr, atr_period,
        )

    shifts: list[StructureShift] = []

    # ══════════════════════════════════════════════════════════════
    # BULLISH SHIFT — need LL then break ABOVE the prior swing high
    # ══════════════════════════════════════════════════════════════
    for i, trigger in enumerate(nodes):
        if trigger.swing_type != "swing_low":
            continue

        # Step ① — prior swing low (the same-type reference)
        ref_low = _find_prev_same_type(nodes, i, "swing_low")
        if ref_low is None:
            if verbose:
                log.debug("  BULL candidate LL idx=%d @%.2f — no prior swing low, skip",
                          trigger.index, trigger.price)
            continue

        # Step ③ — trigger must be a LOWER LOW than ref_low
        if not (trigger.price < ref_low.price):
            if verbose:
                log.debug(
                    "  BULL candidate LL idx=%d @%.2f — not lower than prior low "
                    "idx=%d @%.2f (need %.2f < %.2f), skip",
                    trigger.index, trigger.price,
                    ref_low.index, ref_low.price,
                    trigger.price, ref_low.price,
                )
            continue

        # Step ② — swing high that came BEFORE the reference low
        broken_high = _find_prev_opposite_before(
            nodes, i, "swing_high", before_index=ref_low.index,
        )
        if broken_high is None:
            if verbose:
                log.debug(
                    "  BULL LL idx=%d @%.2f  ref_low idx=%d @%.2f — "
                    "no swing high before ref_low, skip",
                    trigger.index, trigger.price,
                    ref_low.index, ref_low.price,
                )
            continue

        # If the reference low is not below the broken high, the geometry
        # is degenerate (high should be above the low that followed it).
        if broken_high.price <= ref_low.price:
            if verbose:
                log.debug(
                    "  BULL LL idx=%d @%.2f — broken high idx=%d @%.2f is not "
                    "above ref_low idx=%d @%.2f, geometry invalid, skip",
                    trigger.index, trigger.price,
                    broken_high.index, broken_high.price,
                    ref_low.index, ref_low.price,
                )
            continue

        if verbose:
            log.debug(
                "  BULL 4-step candidate ✓  LL idx=%d @%.2f  (below ref_low idx=%d @%.2f)"
                "  break target = swing high idx=%d @%.2f",
                trigger.index, trigger.price,
                ref_low.index, ref_low.price,
                broken_high.index, broken_high.price,
            )

        # Step ④ — scan forward from trigger for close ABOVE broken_high
        trig_pos = pos_of.get(int(trigger.index))
        if trig_pos is None:
            if verbose:
                log.debug("    trigger idx=%d not in bars, skip", trigger.index)
            continue

        for j in range(trig_pos + 1, n):
            atr = _atr_at(bars, j, atr_period)
            if atr <= 0.0:
                continue
            thr = broken_high.price + min_break_atr * atr
            c = bars[j]
            if c.close > thr:
                dist = float(c.close - broken_high.price)
                dist_atr = float(dist / atr)
                shifts.append(StructureShift(
                    direction="bullish",
                    trigger_node=trigger,
                    broken_node=broken_high,
                    reference_node=ref_low,
                    break_index=int(c.index),
                    break_unix=int(c.unix_time),
                    break_close=float(c.close),
                    break_distance=dist,
                    break_distance_atr=dist_atr,
                    atr_at_break=float(atr),
                ))
                if verbose:
                    log.debug(
                        "    BULL BREAK CONFIRMED at idx=%d  close=%.2f  "
                        "level=%.2f  thr=%.2f  (+%.2f = %.2f×ATR)  ATR=%.2f",
                        c.index, c.close,
                        broken_high.price, thr,
                        dist, dist_atr, atr,
                    )
                break
        else:
            if verbose:
                log.debug(
                    "    BULL setup did not confirm — no close above %.2f "
                    "in %d forward bars",
                    broken_high.price, n - trig_pos - 1,
                )

    # ══════════════════════════════════════════════════════════════
    # BEARISH SHIFT — need HH then break BELOW the prior swing low
    # ══════════════════════════════════════════════════════════════
    for i, trigger in enumerate(nodes):
        if trigger.swing_type != "swing_high":
            continue

        # Step ① — prior swing high
        ref_high = _find_prev_same_type(nodes, i, "swing_high")
        if ref_high is None:
            if verbose:
                log.debug("  BEAR candidate HH idx=%d @%.2f — no prior swing high, skip",
                          trigger.index, trigger.price)
            continue

        # Step ③ — trigger must be a HIGHER HIGH
        if not (trigger.price > ref_high.price):
            if verbose:
                log.debug(
                    "  BEAR candidate HH idx=%d @%.2f — not higher than prior high "
                    "idx=%d @%.2f (need %.2f > %.2f), skip",
                    trigger.index, trigger.price,
                    ref_high.index, ref_high.price,
                    trigger.price, ref_high.price,
                )
            continue

        # Step ② — swing low before the reference high
        broken_low = _find_prev_opposite_before(
            nodes, i, "swing_low", before_index=ref_high.index,
        )
        if broken_low is None:
            if verbose:
                log.debug(
                    "  BEAR HH idx=%d @%.2f  ref_high idx=%d @%.2f — "
                    "no swing low before ref_high, skip",
                    trigger.index, trigger.price,
                    ref_high.index, ref_high.price,
                )
            continue

        if broken_low.price >= ref_high.price:
            if verbose:
                log.debug(
                    "  BEAR HH idx=%d @%.2f — broken low idx=%d @%.2f is not "
                    "below ref_high idx=%d @%.2f, geometry invalid, skip",
                    trigger.index, trigger.price,
                    broken_low.index, broken_low.price,
                    ref_high.index, ref_high.price,
                )
            continue

        if verbose:
            log.debug(
                "  BEAR 4-step candidate ✓  HH idx=%d @%.2f  (above ref_high idx=%d @%.2f)"
                "  break target = swing low idx=%d @%.2f",
                trigger.index, trigger.price,
                ref_high.index, ref_high.price,
                broken_low.index, broken_low.price,
            )

        # Step ④ — scan forward from trigger for close BELOW broken_low
        trig_pos = pos_of.get(int(trigger.index))
        if trig_pos is None:
            if verbose:
                log.debug("    trigger idx=%d not in bars, skip", trigger.index)
            continue

        for j in range(trig_pos + 1, n):
            atr = _atr_at(bars, j, atr_period)
            if atr <= 0.0:
                continue
            thr = broken_low.price - min_break_atr * atr
            c = bars[j]
            if c.close < thr:
                dist = float(broken_low.price - c.close)
                dist_atr = float(dist / atr)
                shifts.append(StructureShift(
                    direction="bearish",
                    trigger_node=trigger,
                    broken_node=broken_low,
                    reference_node=ref_high,
                    break_index=int(c.index),
                    break_unix=int(c.unix_time),
                    break_close=float(c.close),
                    break_distance=dist,
                    break_distance_atr=dist_atr,
                    atr_at_break=float(atr),
                ))
                if verbose:
                    log.debug(
                        "    BEAR BREAK CONFIRMED at idx=%d  close=%.2f  "
                        "level=%.2f  thr=%.2f  (-%.2f = %.2f×ATR)  ATR=%.2f",
                        c.index, c.close,
                        broken_low.price, thr,
                        dist, dist_atr, atr,
                    )
                break
        else:
            if verbose:
                log.debug(
                    "    BEAR setup did not confirm — no close below %.2f "
                    "in %d forward bars",
                    broken_low.price, n - trig_pos - 1,
                )

    # ══════════════════════════════════════════════════════════════
    # RESULT
    # ══════════════════════════════════════════════════════════════
    shifts.sort(key=lambda s: s.break_unix)
    latest = shifts[-1] if shifts else None
    minutes_since = (as_of - latest.break_unix) / 60.0 if latest else -1.0

    if verbose:
        log.debug(
            "MSS scan done  %s %s  shifts=%d  latest=%s  age=%.0fmin",
            symbol, tf, len(shifts),
            latest.direction if latest else "none",
            minutes_since,
        )

    return MSSResult(
        symbol=symbol,
        tf=tf,
        as_of_unix=as_of,
        detected=latest is not None,
        latest=latest,
        shifts=shifts,
        last_high=result.last_high,
        last_low=result.last_low,
        minutes_since_break=minutes_since,
    )


__all__ = [
    "StructureShift", "MSSResult", "measure",
    "DEFAULT_MIN_BREAK_ATR", "DEFAULT_ATR_PERIOD",
]