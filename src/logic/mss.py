# src/logic/mss.py
"""
Market Structure Shift (MSS) — 4-step pattern, price-based, Option B (closest high).

THE PATTERN (bullish shift, down → up):
    ① reference low  L1
    ② swing high CLOSEST to L2  H1
    ③ lower low  L2  (L2.price < L1.price)        ← structure break (LL)
    ④ price CLOSES above H1 (by ≥ min_break_atr × ATR) → BULLISH MSS CONFIRMED

THE PATTERN (bearish shift, up → down):
    ① reference high H1
    ② swing low CLOSEST to H2  L1
    ③ higher high H2  (H2.price > H1.price)       ← structure break (HH)
    ④ price CLOSES below L1 (by ≥ min_break_atr × ATR) → BEARISH MSS CONFIRMED

TWO-STAGE EVENTS:
    • CandidateMSS (confirmed=False) — LL/HH formed, break level known,
       break hasn't happened yet. Emitted on the trigger bar close.
    • MSSConfirmed (confirmed=True) — a later bar closed past the break
       level. Emitted on the break bar close.

    Both carry the same reference_/trigger_/break_level_ fields. The
    confirmed flag + break_* fields distinguish them.

L1 COMPARISON — SIMPLE:
    The LL/HH check compares L2 vs L1 by price only. Intermediate lows
    between L1 and L2 are NOT considered — they don't change whether L2
    is a lower low than L1.

WHY CLOSEST HIGH (Option B):
    H1 is the swing high nearest to L2 (before it). That's the "last
    resistance" of the down move — the most recent high price must
    reclaim to prove the shift. Earlier highs between L1 and L2 are
    NOT the break level — they were already passed on the way down.

RESULT TYPES:
    measure() accepts either FractalResult or FullFractalResult — both
    expose `.nodes`. last_high / last_low are computed internally from
    the nodes list (no dependency on FractalResult's @property).

CONFIG:
    min_break_atr = 0.5    break must exceed level by ≥ 0.5 × ATR
    atr_period    = 14     Wilder's ATR period

THE API:
    from src.logic.mss import measure
    result = measure(bars, fractal_result)   # or full_fractal_result
    # result.candidates — candidate MSS (confirmed=False)
    # result.confirmed  — confirmed MSS (confirmed=True)
    # result.latest     — most recent event (candidate or confirmed)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from src.data_structures.structures import Candle
from src.logic.fractals import FractalNode


log = logging.getLogger(__name__)


# ── tunables ───────────────────────────────────────────────────────
DEFAULT_MIN_BREAK_ATR = 0.5
DEFAULT_ATR_PERIOD    = 14


# ── output shapes ──────────────────────────────────────────────────
@dataclass(frozen=True, slots=True)
class MSSEvent:
    """
    One MSS observation — either a candidate or a confirmed shift.

    Same reference_/trigger_/break_level_ fields for both stages.
    confirmed=True means a later bar closed past the break level.
    """
    # identity
    symbol: str
    tf: str
    direction: str              # "bullish" | "bearish"

    # reference — L1 (bullish: prior low; bearish: prior high)
    reference_price: float
    reference_index: int
    reference_unix: int

    # trigger — L2 (bullish: the LL; bearish: the HH)
    trigger_price: float
    trigger_index: int
    trigger_unix: int

    # break level — H1 (bullish: closest high before L2; bearish: closest low before H2)
    break_level_price: float
    break_level_index: int
    break_level_unix: int

    # detection time — when this event was emitted
    detected_unix: int
    detected_index: int

    # confirmed?
    confirmed: bool

    # break details — only populated when confirmed=True
    break_price: Optional[float] = None
    break_index: Optional[int] = None
    break_unix: Optional[int] = None
    break_distance_atr: Optional[float] = None
    atr_at_break: Optional[float] = None

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "tf": self.tf,
            "direction": self.direction,
            "reference_price": round(self.reference_price, 5),
            "reference_index": self.reference_index,
            "reference_unix": self.reference_unix,
            "trigger_price": round(self.trigger_price, 5),
            "trigger_index": self.trigger_index,
            "trigger_unix": self.trigger_unix,
            "break_level_price": round(self.break_level_price, 5),
            "break_level_index": self.break_level_index,
            "break_level_unix": self.break_level_unix,
            "detected_unix": self.detected_unix,
            "detected_index": self.detected_index,
            "confirmed": self.confirmed,
            "break_price": round(self.break_price, 5) if self.break_price is not None else None,
            "break_index": self.break_index,
            "break_unix": self.break_unix,
            "break_distance_atr": round(self.break_distance_atr, 3) if self.break_distance_atr is not None else None,
            "atr_at_break": round(self.atr_at_break, 4) if self.atr_at_break is not None else None,
        }


@dataclass(frozen=True, slots=True)
class MSSResult:
    """Snapshot of everything the MSS detector found in this scan."""
    symbol: str
    tf: str
    as_of_unix: int
    events: list[MSSEvent]           # all events (candidates + confirmed), sorted by detected_unix
    latest: Optional[MSSEvent]       # most recent event (candidate or confirmed)
    last_high: Optional[FractalNode]
    last_low: Optional[FractalNode]

    @property
    def candidates(self) -> list[MSSEvent]:
        return [e for e in self.events if not e.confirmed]

    @property
    def confirmed(self) -> list[MSSEvent]:
        return [e for e in self.events if e.confirmed]

    @property
    def detected(self) -> bool:
        """True if at least one confirmed MSS exists in the window."""
        return any(e.confirmed for e in self.events)

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "tf": self.tf,
            "as_of": self.as_of_unix,
            "detected": self.detected,
            "event_count": len(self.events),
            "candidate_count": len(self.candidates),
            "confirmed_count": len(self.confirmed),
            "latest": self.latest.to_dict() if self.latest else None,
            "events": [e.to_dict() for e in self.events],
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


def _last_of_type(
    nodes: list[FractalNode],
    swing_type: str,
) -> Optional[FractalNode]:
    """
    Return the most recent node of `swing_type` in `nodes`, or None.

    Used for last_high / last_low on MSSResult — computed from the
    nodes list so the caller can pass either FractalResult (whose
    last_high / last_low are @property) or FullFractalResult (which
    has neither).
    """
    for nd in reversed(nodes):
        if nd.swing_type == swing_type:
            return nd
    return None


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


def _find_last_opposite_between(
    nodes: list[FractalNode],
    start_index: int,        # L1 (exclusive)
    end_index: int,          # L2 (exclusive)
    swing_type: str,         # "swing_high" for bullish, "swing_low" for bearish
) -> Optional[FractalNode]:
    """
    Find the swing node of `swing_type` with the HIGHEST index strictly
    between start_index and end_index.

    This is Option B — the swing closest to the trigger (L2/H2).
    """
    best: Optional[FractalNode] = None
    for nd in nodes:
        if nd.swing_type != swing_type:
            continue
        if not (start_index < nd.index < end_index):
            continue
        if best is None or nd.index > best.index:
            best = nd
    return best


# ── THE API ────────────────────────────────────────────────────────
def measure(
    bars: Sequence[Candle],
    result,
    *,
    min_break_atr: float = DEFAULT_MIN_BREAK_ATR,
    atr_period: int = DEFAULT_ATR_PERIOD,
    verbose: bool = True,
) -> Optional[MSSResult]:
    """
    Detect the 4-step MSS pattern in `bars` using `result.nodes`.

    `result` may be either a FractalResult or a FullFractalResult —
    both expose `.nodes`. last_high / last_low are computed internally
    from the nodes list, so we don't depend on FractalResult-specific
    properties.

    Prices, not labels. Two-stage events — candidate (confirmed=False)
    and confirmed (confirmed=True) — emitted for both directions.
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

    events: list[MSSEvent] = []

    # ══════════════════════════════════════════════════════════════
    # BULLISH SHIFT — LL, break ABOVE the CLOSEST high between L1 and L2
    # ══════════════════════════════════════════════════════════════
    for i, trigger in enumerate(nodes):
        if trigger.swing_type != "swing_low":
            continue

        # ① reference low — the prior swing low (L1)
        ref_low = _find_prev_same_type(nodes, i, "swing_low")
        if ref_low is None:
            continue

        # ③ trigger must be a LOWER LOW than L1 (price-only comparison)
        if not (trigger.price < ref_low.price):
            continue

        # ② break level — the CLOSEST swing high between L1 and L2
        broken_high = _find_last_opposite_between(
            nodes,
            start_index=ref_low.index,
            end_index=trigger.index,
            swing_type="swing_high",
        )
        if broken_high is None:
            if verbose:
                log.debug(
                    "  BULL L2=%d @%.2f  L1=%d @%.2f — no swing high between, skip",
                    trigger.index, trigger.price,
                    ref_low.index, ref_low.price,
                )
            continue

        if verbose:
            log.debug(
                "  BULL pattern ✓  L1=%d @%.2f → H1=%d @%.2f (closest high) → "
                "L2=%d @%.2f (LL)",
                ref_low.index, ref_low.price,
                broken_high.index, broken_high.price,
                trigger.index, trigger.price,
            )

        # Emit candidate — LL formed, break level known, not yet confirmed
        events.append(MSSEvent(
            symbol=symbol, tf=tf, direction="bullish",
            reference_price=ref_low.price,
            reference_index=int(ref_low.index),
            reference_unix=int(ref_low.unix_time),
            trigger_price=trigger.price,
            trigger_index=int(trigger.index),
            trigger_unix=int(trigger.unix_time),
            break_level_price=broken_high.price,
            break_level_index=int(broken_high.index),
            break_level_unix=int(broken_high.unix_time),
            detected_unix=int(trigger.unix_time),
            detected_index=int(trigger.index),
            confirmed=False,
        ))

        # ④ scan forward from L2 for close ABOVE break level
        trig_pos = pos_of.get(int(trigger.index))
        if trig_pos is None:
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

                events.append(MSSEvent(
                    symbol=symbol, tf=tf, direction="bullish",
                    reference_price=ref_low.price,
                    reference_index=int(ref_low.index),
                    reference_unix=int(ref_low.unix_time),
                    trigger_price=trigger.price,
                    trigger_index=int(trigger.index),
                    trigger_unix=int(trigger.unix_time),
                    break_level_price=broken_high.price,
                    break_level_index=int(broken_high.index),
                    break_level_unix=int(broken_high.unix_time),
                    detected_unix=int(c.unix_time),
                    detected_index=int(c.index),
                    confirmed=True,
                    break_price=float(c.close),
                    break_index=int(c.index),
                    break_unix=int(c.unix_time),
                    break_distance_atr=dist_atr,
                    atr_at_break=float(atr),
                ))

                if verbose:
                    log.debug(
                        "    BULL BREAK CONFIRMED  idx=%d  close=%.2f  "
                        "level=%.2f  (+%.2f = %.2f×ATR)",
                        c.index, c.close, broken_high.price,
                        dist, dist_atr,
                    )
                break

    # ══════════════════════════════════════════════════════════════
    # BEARISH SHIFT — HH, break BELOW the CLOSEST low between H1 and H2
    # ══════════════════════════════════════════════════════════════
    for i, trigger in enumerate(nodes):
        if trigger.swing_type != "swing_high":
            continue

        # ① reference high — prior swing high (H1)
        ref_high = _find_prev_same_type(nodes, i, "swing_high")
        if ref_high is None:
            continue

        # ③ trigger must be a HIGHER HIGH than H1 (price-only comparison)
        if not (trigger.price > ref_high.price):
            continue

        # ② break level — the CLOSEST swing low between H1 and H2
        broken_low = _find_last_opposite_between(
            nodes,
            start_index=ref_high.index,
            end_index=trigger.index,
            swing_type="swing_low",
        )
        if broken_low is None:
            if verbose:
                log.debug(
                    "  BEAR H2=%d @%.2f  H1=%d @%.2f — no swing low between, skip",
                    trigger.index, trigger.price,
                    ref_high.index, ref_high.price,
                )
            continue

        if verbose:
            log.debug(
                "  BEAR pattern ✓  H1=%d @%.2f → L1=%d @%.2f (closest low) → "
                "H2=%d @%.2f (HH)",
                ref_high.index, ref_high.price,
                broken_low.index, broken_low.price,
                trigger.index, trigger.price,
            )

        # Emit candidate
        events.append(MSSEvent(
            symbol=symbol, tf=tf, direction="bearish",
            reference_price=ref_high.price,
            reference_index=int(ref_high.index),
            reference_unix=int(ref_high.unix_time),
            trigger_price=trigger.price,
            trigger_index=int(trigger.index),
            trigger_unix=int(trigger.unix_time),
            break_level_price=broken_low.price,
            break_level_index=int(broken_low.index),
            break_level_unix=int(broken_low.unix_time),
            detected_unix=int(trigger.unix_time),
            detected_index=int(trigger.index),
            confirmed=False,
        ))

        # ④ scan forward from H2 for close BELOW break level
        trig_pos = pos_of.get(int(trigger.index))
        if trig_pos is None:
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

                events.append(MSSEvent(
                    symbol=symbol, tf=tf, direction="bearish",
                    reference_price=ref_high.price,
                    reference_index=int(ref_high.index),
                    reference_unix=int(ref_high.unix_time),
                    trigger_price=trigger.price,
                    trigger_index=int(trigger.index),
                    trigger_unix=int(trigger.unix_time),
                    break_level_price=broken_low.price,
                    break_level_index=int(broken_low.index),
                    break_level_unix=int(broken_low.unix_time),
                    detected_unix=int(c.unix_time),
                    detected_index=int(c.index),
                    confirmed=True,
                    break_price=float(c.close),
                    break_index=int(c.index),
                    break_unix=int(c.unix_time),
                    break_distance_atr=dist_atr,
                    atr_at_break=float(atr),
                ))

                if verbose:
                    log.debug(
                        "    BEAR BREAK CONFIRMED  idx=%d  close=%.2f  "
                        "level=%.2f  (-%.2f = %.2f×ATR)",
                        c.index, c.close, broken_low.price,
                        dist, dist_atr,
                    )
                break

    # ══════════════════════════════════════════════════════════════
    # RESULT
    # ══════════════════════════════════════════════════════════════
    events.sort(key=lambda e: (e.detected_unix, e.detected_index))
    latest = events[-1] if events else None

    # last_high / last_low — computed from nodes, not from result's
    # properties (which only FractalResult has, not FullFractalResult).
    last_high = _last_of_type(nodes, "swing_high")
    last_low = _last_of_type(nodes, "swing_low")

    if verbose:
        n_cand = sum(1 for e in events if not e.confirmed)
        n_conf = sum(1 for e in events if e.confirmed)
        log.debug(
            "MSS scan done  %s %s  events=%d (candidates=%d confirmed=%d)  "
            "latest=%s",
            symbol, tf, len(events), n_cand, n_conf,
            (latest.direction + " " + ("confirmed" if latest.confirmed else "candidate"))
            if latest else "none",
        )

    return MSSResult(
        symbol=symbol,
        tf=tf,
        as_of_unix=as_of,
        events=events,
        latest=latest,
        last_high=last_high,
        last_low=last_low,
    )


__all__ = [
    "MSSEvent", "MSSResult", "measure",
    "DEFAULT_MIN_BREAK_ATR", "DEFAULT_ATR_PERIOD",
]