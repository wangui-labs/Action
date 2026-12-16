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





"""
. Add the bars_to_break field. It's 3 lines in mss.py, 2 lines in printer.py, and it's the data you need to evaluate the "fast patterns" question. One commit, one data field.

2. Add the minimum-gap filter — reference_index → trigger_index gap ≥ N. This is the biggest signal-quality lever. 1m: N=5. 5m: N=5. 15m: N=3. 1h: N=3. 4h: N=2. D: N=1.

python
DEFAULT_MIN_REFERENCE_GAP_BY_TF = {
    "1m":  5,
    "5m":  5,
    "15m": 3,
    "1h":  3,
    "4h":  2,
    "D":   1,
}
Without this, every tiny LL/HH on 1m fires an MSS — the whipsawing you see at 23:49:47 is the symptom. With this, only structured LLs/HHs count as triggers.

3. Then look at the confirmed/unconfirmed ratio. With the min-gap filter in place:

If confirmed count drops from 7 to 3 → the filter removed 4 fast-but-confirmed events (did we lose good ones?).

If confirmed count stays 7 → the filter removed only noise (good).

4. Try min_break_atr = 0.25 — see if confirmed count jumps.

5. Add leg_id correlation — so MSS and leg events can be joined without manual log reading.

The core observation
The MSS detector works — 35 events found in the catch-up, both directions, both stages. The mechanics are right.

The problem is sensitivity. ~80% of candidates don't confirm — many are whipsaw noise on 1m. The fix is the minimum-gap filter — require the LL/HH to be structurally significant (not 4 bars apart on 1m).

After the filter, re-run and compare confirmed counts. If 7 → 4 with the filter, the filter removed 3 fast-confirmations (which ones — real or noise?). That's the analysis to do next.

Want me to write the bars_to_break + minimum-gap filter changes? Two files, ~25 lines. Then re-run and see the filtered count. That's the next step to make MSS actionable — right now it's too sensitive to trade on.
2026-12-15 23:49:47  ─── MSSDetected  XAUUSDm 1h  unix=1797390000  trace=
  direction         : bullish
  reference_price   : 3672.20700  (index 2916, unix 1797343200)
  trigger_price     : 3670.49800  (index 2927, unix 1797386400)
  break_level_price : 3704.30400  (index 2926, unix 1797382800)
  detected_unix     : 1797386400  (bar index 2927)
  confirmed         : False
2026-12-15 23:49:47  ─── MSSDetected  XAUUSDm 5m  unix=1797390000  trace=
  direction         : bullish
  reference_price   : 3693.08900  (index 35095, unix 1797382200)
  trigger_price     : 3677.04000  (index 35106, unix 1797385500)
  break_level_price : 3689.30300  (index 35103, unix 1797384600)
  detected_unix     : 1797390000  (bar index 35121)
  confirmed         : True
  break_price       : 3693.12900
  break_index       : 35121
  break_unix        : 1797390000
  break_distance_atr: 0.617
  atr_at_break      : 6.1970
2026-12-15 23:49:47  ─── MSSDetected  XAUUSDm 5m  unix=1797390000  trace=
  direction         : bullish
  reference_price   : 3677.04000  (index 35106, unix 1797385500)
  trigger_price     : 3670.49800  (index 35111, unix 1797387000)
  break_level_price : 3689.75100  (index 35108, unix 1797386100)
  detected_unix     : 1797390000  (bar index 35121)
  confirmed         : True
  break_price       : 3693.12900
  break_index       : 35121
  break_unix        : 1797390000
  break_distance_atr: 0.545
  atr_at_break      : 6.1970
2026-12-15 23:49:47  ─── MSSDetected  XAUUSDm 1m  unix=1797390000  trace=
  direction         : bearish
  reference_price   : 3685.82100  (index 175324, unix 1797389700)
  trigger_price     : 3688.91400  (index 175328, unix 1797389940)
  break_level_price : 3682.91000  (index 175326, unix 1797389820)
  detected_unix     : 1797389940  (bar index 175328)
  confirmed         : False
2026-12-15 23:49:47  ─── MSSDetected  XAUUSDm 1m  unix=1797390120  trace=
  direction         : bullish
  reference_price   : 3685.15300  (index 175235, unix 1797384360)
  trigger_price     : 3684.15100  (index 175238, unix 1797384540)
  break_level_price : 3688.78100  (index 175236, unix 1797384420)
  detected_unix     : 1797390120  (bar index 175331)
  confirmed         : True
  break_price       : 3691.34400
  break_index       : 175331
  break_unix        : 1797390120
  break_distance_atr: 1.079
  atr_at_break      : 2.3759
2026-12-15 23:49:47  ─── MSSDetected  XAUUSDm 1m  unix=1797390120  trace=
  direction         : bullish
  reference_price   : 3684.15100  (index 175238, unix 1797384540)
  trigger_price     : 3683.49300  (index 175241, unix 1797384720)
  break_level_price : 3689.30300  (index 175240, unix 1797384660)
  detected_unix     : 1797390120  (bar index 175331)
  confirmed         : True
  break_price       : 3691.34400
  break_index       : 175331
  break_unix        : 1797390120
  break_distance_atr: 0.859
  atr_at_break      : 2.3759
2026-12-15 23:49:47  ─── MSSDetected  XAUUSDm 1m  unix=1797390180  trace=
  direction         : bullish
  reference_price   : 3688.54000  (index 175230, unix 1797384060)
  trigger_price     : 3685.64300  (index 175233, unix 1797384240)
  break_level_price : 3691.18600  (index 175232, unix 1797384180)
  detected_unix     : 1797390180  (bar index 175332)
  confirmed         : True
  break_price       : 3693.83500
  break_index       : 175332
  break_unix        : 1797390180
  break_distance_atr: 1.119
  atr_at_break      : 2.3678
2026-12-15 23:49:47  ─── MSSDetected  XAUUSDm 1m  unix=1797390540  trace=
  direction         : bearish
  reference_price   : 3694.57300  (index 175333, unix 1797390240)
  trigger_price     : 3694.82300  (index 175337, unix 1797390480)
  break_level_price : 3691.52000  (index 175335, unix 1797390360)
  detected_unix     : 1797390480  (bar index 175337)
  confirmed         : False
2026-12-15 23:49:47  ─── MSSDetected  XAUUSDm 1m  unix=1797390540  trace=
  direction         : bearish
  reference_price   : 3694.57300  (index 175333, unix 1797390240)
  trigger_price     : 3694.82300  (index 175337, unix 1797390480)
  break_level_price : 3691.52000  (index 175335, unix 1797390360)
  detected_unix     : 1797390540  (bar index 175338)
  confirmed         : True
  break_price       : 3688.50000
  break_index       : 175338
  break_unix        : 1797390540
  break_distance_atr: 1.220
  atr_at_break      : 2.4755
2026-12-15 23:49:47  ─── MSSDetected  XAUUSDm 5m  unix=1797390600  trace=
  direction         : bearish
  reference_price   : 3687.78500  (index 35117, unix 1797388800)
  trigger_price     : 3694.82300  (index 35122, unix 1797390300)
  break_level_price : 3679.91700  (index 35118, unix 1797389100)
  detected_unix     : 1797390300  (bar index 35122)
  confirmed         : False
2026-12-15 23:49:47  ─── MSSDetected  XAUUSDm 1m  unix=1797390660  trace=
  direction         : bullish
  reference_price   : 3691.52000  (index 175335, unix 1797390360)
  trigger_price     : 3687.88400  (index 175339, unix 1797390600)
  break_level_price : 3694.82300  (index 175337, unix 1797390480)
  detected_unix     : 1797390600  (bar index 175339)
  confirmed         : False
2026-12-15 23:49:47  ─── MSSDetected  XAUUSDm 15m  unix=1797390900  trace=
  direction         : bearish
  reference_price   : 3689.75100  (index 11702, unix 1797385500)
  trigger_price     : 3694.82300  (index 11707, unix 1797390000)
  break_level_price : 3670.49800  (index 11703, unix 1797386400)
  detected_unix     : 1797390000  (bar index 11707)
  confirmed         : False
2026-12-15 23:49:47  ─── MSSDetected  XAUUSDm 1m  unix=1797391260  trace=
  direction         : bullish
  reference_price   : 3688.57600  (index 175347, unix 1797391080)
  trigger_price     : 3686.83200  (index 175349, unix 1797391200)
  break_level_price : 3691.11500  (index 175348, unix 1797391140)
  detected_unix     : 1797391200  (bar index 175349)
  confirmed         : False
2026-12-15 23:49:47  ─── MSSDetected  XAUUSDm 1m  unix=1797391560  trace=
  direction         : bullish
  reference_price   : 3686.83200  (index 175349, unix 1797391200)
  trigger_price     : 3682.20000  (index 175354, unix 1797391500)
  break_level_price : 3690.19000  (index 175351, unix 1797391320)
  detected_unix     : 1797391500  (bar index 175354)
  confirmed         : False
2026-12-15 23:49:47  ─── MSSDetected  XAUUSDm 1m  unix=1797391620  trace=
  direction         : bearish
  reference_price   : 3685.82100  (index 175324, unix 1797389700)
  trigger_price     : 3688.91400  (index 175328, unix 1797389940)
  break_level_price : 3682.91000  (index 175326, unix 1797389820)
  detected_unix     : 1797391620  (bar index 175356)
  confirmed         : True
  break_price       : 3681.57600
  break_index       : 175356
  break_unix        : 1797391620
  break_distance_atr: 0.609
  atr_at_break      : 2.1897
2026-12-15 23:49:47  ─── MSSDetected  XAUUSDm 1m  unix=1797391740  trace=
  direction         : bullish
  reference_price   : 3682.20000  (index 175354, unix 1797391500)
  trigger_price     : 3681.18700  (index 175357, unix 1797391680)
  break_level_price : 3684.40500  (index 175355, unix 1797391560)
  detected_unix     : 1797391680  (bar index 175357)
  confirmed         : False
2026-12-15 23:49:47  ─── MSSDetected  XAUUSDm 1m  unix=1797391860  trace=
  direction         : bullish
  reference_price   : 3681.18700  (index 175357, unix 1797391680)
  trigger_price     : 3679.49600  (index 175359, unix 1797391800)
  break_level_price : 3683.11400  (index 175358, unix 1797391740)
  detected_unix     : 1797391800  (bar index 175359)
  confirmed         : False
2026-12-15 23:49:47  ─── MSSDetected  XAUUSDm 1m  unix=1797391860  trace=
  direction         : bullish
  reference_price   : 3681.18700  (index 175357, unix 1797391680)
  trigger_price     : 3679.49600  (index 175359, unix 1797391800)
  break_level_price : 3683.11400  (index 175358, unix 1797391740)
  detected_unix     : 1797391860  (bar index 175360)
  confirmed         : True
  break_price       : 3684.95600
  break_index       : 175360
  break_unix        : 1797391860
  break_distance_atr: 0.795
  atr_at_break      : 2.3180
2026-12-15 23:49:47  ─── MSSDetected  XAUUSDm 1m  unix=1797391980  trace=
  direction         : bearish
  reference_price   : 3683.11400  (index 175358, unix 1797391740)
  trigger_price     : 3685.28700  (index 175361, unix 1797391920)
  break_level_price : 3679.49600  (index 175359, unix 1797391800)
  detected_unix     : 1797391920  (bar index 175361)
  confirmed         : False
2026-12-15 23:49:47  ─── MSSDetected  XAUUSDm 5m  unix=1797392100  trace=
  direction         : bullish
  reference_price   : 3687.88400  (index 35123, unix 1797390600)
  trigger_price     : 3679.49600  (index 35127, unix 1797391800)
  break_level_price : 3692.44200  (index 35124, unix 1797390900)
  detected_unix     : 1797391800  (bar index 35127)
  confirmed         : False
2026-12-15 23:49:47  ─── MSSDetected  XAUUSDm 1m  unix=1797392220  trace=
  direction         : bearish
  reference_price   : 3685.28700  (index 175361, unix 1797391920)
  trigger_price     : 3685.63200  (index 175365, unix 1797392160)
  break_level_price : 3682.11700  (index 175363, unix 1797392040)
  detected_unix     : 1797392160  (bar index 175365)
  confirmed         : False
2026-12-15 23:49:47  ─── MSSDetected  XAUUSDm 1m  unix=1797392280  trace=
  direction         : bullish
  reference_price   : 3682.11700  (index 175363, unix 1797392040)
  trigger_price     : 3681.59300  (index 175366, unix 1797392220)
  break_level_price : 3685.63200  (index 175365, unix 1797392160)
  detected_unix     : 1797392220  (bar index 175366)
  confirmed         : False
2026-12-15 23:49:48  ─── MSSDetected  XAUUSDm 1m  unix=1797396480  trace=
  direction         : bullish
  reference_price   : 3682.20000  (index 175354, unix 1797391500)
  trigger_price     : 3681.18700  (index 175357, unix 1797391680)
  break_level_price : 3684.40500  (index 175355, unix 1797391560)
  detected_unix     : 1797396480  (bar index 175375)
  confirmed         : True
  break_price       : 3685.67500
  break_index       : 175375
  break_unix        : 1797396480
  break_distance_atr: 0.689
  atr_at_break      : 1.8443
2026-12-15 23:50:04  ─── MSSDetected  XAUUSDm 5m  unix=1797396300  trace=
  direction         : bearish
  reference_price   : 3685.63200  (index 35128, unix 1797392100)
  trigger_price     : 3687.05600  (index 35131, unix 1797396000)
  break_level_price : 3681.54900  (index 35129, unix 1797392400)
  detected_unix     : 1797396000  (bar index 35131)
  confirmed         : False
2026-12-15 23:52:01  ─── MSSDetected  XAUUSDm 1m  unix=1797396660  trace=
  direction         : bearish
  reference_price   : 3684.55300  (index 175373, unix 1797392640)
  trigger_price     : 3686.54700  (index 175377, unix 1797396600)
  break_level_price : 3682.83500  (index 175374, unix 1797392700)
  detected_unix     : 1797396600  (bar index 175377)
  confirmed         : False
2026-12-15 23:55:02  ─── MSSDetected  XAUUSDm 1m  unix=1797396840  trace=
  direction         : bullish
  reference_price   : 3682.11700  (index 175363, unix 1797392040)
  trigger_price     : 3681.59300  (index 175366, unix 1797392220)
  break_level_price : 3685.63200  (index 175365, unix 1797392160)
  detected_unix     : 1797396840  (bar index 175381)
  confirmed         : True
  break_price       : 3686.50900
  break_index       : 175381
  break_unix        : 1797396840
  break_distance_atr: 0.642
  atr_at_break      : 1.3656
2026-12-16 00:02:02  ─── MSSDetected  XAUUSDm 1m  unix=1797397260  trace=
  direction         : bearish
  reference_price   : 3686.92500  (index 175380, unix 1797396780)
  trigger_price     : 3690.44400  (index 175387, unix 1797397200)
  break_level_price : 3685.55800  (index 175381, unix 1797396840)
  detected_unix     : 1797397200  (bar index 175387)
  confirmed         : False
2026-12-16 00:07:02  ─── MSSDetected  XAUUSDm 1m  unix=1797397560  trace=
  direction         : bearish
  reference_price   : 3688.72400  (index 175390, unix 1797397380)
  trigger_price     : 3689.27500  (index 175392, unix 1797397500)
  break_level_price : 3685.89600  (index 175391, unix 1797397440)
  detected_unix     : 1797397500  (bar index 175392)
  confirmed         : False
2026-12-16 00:10:02  ─── MSSDetected  XAUUSDm 1m  unix=1797397740  trace=
  direction         : bearish
  reference_price   : 3689.27500  (index 175392, unix 1797397500)
  trigger_price     : 3690.74800  (index 175395, unix 1797397680)
  break_level_price : 3687.57200  (index 175394, unix 1797397620)
  detected_unix     : 1797397680  (bar index 175395)
  confirmed         : False
2026-12-16 00:12:02  ─── MSSDetected  XAUUSDm 1m  unix=1797397860  trace=
  direction         : bullish
  reference_price   : 3686.83200  (index 175349, unix 1797391200)
  trigger_price     : 3682.20000  (index 175354, unix 1797391500)
  break_level_price : 3690.19000  (index 175351, unix 1797391320)
  detected_unix     : 1797397860  (bar index 175398)
  confirmed         : True
  break_price       : 3692.00400
  break_index       : 175398
  break_unix        : 1797397860
  break_distance_atr: 0.926
  atr_at_break      : 1.9596
2026-12-16 00:13:02  ─── MSSDetected  XAUUSDm 1m  unix=1797397920  trace=
  direction         : bullish
  reference_price   : 3688.57600  (index 175347, unix 1797391080)
  trigger_price     : 3686.83200  (index 175349, unix 1797391200)
  break_level_price : 3691.11500  (index 175348, unix 1797391140)
  detected_unix     : 1797397920  (bar index 175399)
  confirmed         : True
  break_price       : 3693.51900
  break_index       : 175399
  break_unix        : 1797397920
  break_distance_atr: 1.188
  atr_at_break      : 2.0241
2026-12-16 00:17:01  ─── MSSDetected  XAUUSDm 1m  unix=1797398160  trace=
  direction         : bearish
  reference_price   : 3693.62100  (index 175400, unix 1797397980)
  trigger_price     : 3694.19400  (index 175402, unix 1797398100)
  break_level_price : 3692.14600  (index 175401, unix 1797398040)
  detected_unix     : 1797398100  (bar index 175402)
  confirmed         : False
2026-12-16 00:17:01  ─── MSSDetected  XAUUSDm 1m  unix=1797398160  trace=
  direction         : bearish
  reference_price   : 3693.62100  (index 175400, unix 1797397980)
  trigger_price     : 3694.19400  (index 175402, unix 1797398100)
  break_level_price : 3692.14600  (index 175401, unix 1797398040)
  detected_unix     : 1797398160  (bar index 175403)
  confirmed         : True
  break_price       : 3691.17300
  break_index       : 175403
  break_unix        : 1797398160
  break_distance_atr: 0.530
  atr_at_break      : 1.8361
2026-12-16 00:19:02  ─── MSSDetected  XAUUSDm 1m  unix=1797398280  trace=
  direction         : bullish
  reference_price   : 3692.14600  (index 175401, unix 1797398040)
  trigger_price     : 3690.57100  (index 175404, unix 1797398220)
  break_level_price : 3694.19400  (index 175402, unix 1797398100)
  detected_unix     : 1797398220  (bar index 175404)
  confirmed         : False
2026-12-16 00:24:02  ─── MSSDetected  XAUUSDm 1m  unix=1797398580  trace=
  direction         : bullish
  reference_price   : 3690.57100  (index 175404, unix 1797398220)
  trigger_price     : 3689.72900  (index 175409, unix 1797398520)
  break_level_price : 3693.07200  (index 175408, unix 1797398460)
  detected_unix     : 1797398520  (bar index 175409)
  confirmed         : False
2026-12-16 00:25:04  ─── MSSDetected  XAUUSDm 5m  unix=1797398400  trace=
  direction         : bearish
  reference_price   : 3687.05600  (index 35131, unix 1797396000)
  trigger_price     : 3694.19400  (index 35138, unix 1797398100)
  break_level_price : 3685.60500  (index 35135, unix 1797397200)
  detected_unix     : 1797398100  (bar index 35138)
  confirmed         : False
2026-12-16 00:28:02  ─── MSSDetected  XAUUSDm 1m  unix=1797398820  trace=
  direction         : bullish
  reference_price   : 3689.72900  (index 175409, unix 1797398520)
  trigger_price     : 3688.14200  (index 175413, unix 1797398760)
  break_level_price : 3692.90800  (index 175412, unix 1797398700)
  detected_unix     : 1797398760  (bar index 175413)
  confirmed         : False
2026-12-16 00:32:02  ─── MSSDetected  XAUUSDm 1m  unix=1797399060  trace=
  direction         : bearish
  reference_price   : 3689.27500  (index 175392, unix 1797397500)
  trigger_price     : 3690.74800  (index 175395, unix 1797397680)
  break_level_price : 3687.57200  (index 175394, unix 1797397620)
  detected_unix     : 1797399060  (bar index 175418)
  confirmed         : True
  break_price       : 3686.10300
  break_index       : 175418
  break_unix        : 1797399060
  break_distance_atr: 0.664
  atr_at_break      : 2.2134
2026-12-16 00:33:02  ─── MSSDetected  XAUUSDm 1m  unix=1797399120  trace=
  direction         : bullish
  reference_price   : 3688.14200  (index 175413, unix 1797398760)
  trigger_price     : 3684.49800  (index 175418, unix 1797399060)
  break_level_price : 3690.86800  (index 175417, unix 1797399000)
  detected_unix     : 1797399060  (bar index 175418)
  confirmed         : False
2026-12-16 00:38:02  ─── MSSDetected  XAUUSDm 1m  unix=1797399420  trace=
  direction         : bearish
  reference_price   : 3689.42200  (index 175421, unix 1797399240)
  trigger_price     : 3693.01800  (index 175423, unix 1797399360)
  break_level_price : 3687.13800  (index 175422, unix 1797399300)
  detected_unix     : 1797399360  (bar index 175423)
  confirmed         : False
2026-12-16 00:40:04  ─── MSSDetected  XAUUSDm 5m  unix=1797399300  trace=
  direction         : bullish
  reference_price   : 3685.60500  (index 35135, unix 1797397200)
  trigger_price     : 3684.49800  (index 35141, unix 1797399000)
  break_level_price : 3694.19400  (index 35138, unix 1797398100)
  detected_unix     : 1797399000  (bar index 35141)
  confirmed         : False
2026-12-16 00:42:01  ─── MSSDetected  XAUUSDm 1m  unix=1797399660  trace=
  direction         : bullish
  reference_price   : 3687.13800  (index 175422, unix 1797399300)
  trigger_price     : 3685.56000  (index 175427, unix 1797399600)
  break_level_price : 3693.01800  (index 175423, unix 1797399360)
  detected_unix     : 1797399600  (bar index 175427)
  confirmed         : False
2026-12-16 00:45:01  ─── MSSDetected  XAUUSDm 1m  unix=1797399840  trace=
  direction         : bearish
  reference_price   : 3686.92500  (index 175380, unix 1797396780)
  trigger_price     : 3690.44400  (index 175387, unix 1797397200)
  break_level_price : 3685.55800  (index 175381, unix 1797396840)
  detected_unix     : 1797399840  (bar index 175431)
  confirmed         : True
  break_price       : 3683.46400
  break_index       : 175431
  break_unix        : 1797399840
  break_distance_atr: 0.787
  atr_at_break      : 2.6616
2026-12-16 00:45:01  ─── MSSDetected  XAUUSDm 1m  unix=1797399840  trace=
  direction         : bearish
  reference_price   : 3688.72400  (index 175390, unix 1797397380)
  trigger_price     : 3689.27500  (index 175392, unix 1797397500)
  break_level_price : 3685.89600  (index 175391, unix 1797397440)
  detected_unix     : 1797399840  (bar index 175431)
  confirmed         : True
  break_price       : 3683.46400
  break_index       : 175431
  break_unix        : 1797399840
  break_distance_atr: 0.914
  atr_at_break      : 2.6616
2026-12-16 00:45:01  ─── MSSDetected  XAUUSDm 1m  unix=1797399840  trace=
  direction         : bearish
  reference_price   : 3689.42200  (index 175421, unix 1797399240)
  trigger_price     : 3693.01800  (index 175423, unix 1797399360)
  break_level_price : 3687.13800  (index 175422, unix 1797399300)
  detected_unix     : 1797399840  (bar index 175431)
  confirmed         : True
  break_price       : 3683.46400
  break_index       : 175431
  break_unix        : 1797399840
  break_distance_atr: 1.380
  atr_at_break      : 2.6616
2026-12-16 00:45:03  ─── MSSDetected  XAUUSDm 5m  unix=1797399600  trace=
  direction         : bearish
  reference_price   : 3687.05600  (index 35131, unix 1797396000)
  trigger_price     : 3694.19400  (index 35138, unix 1797398100)
  break_level_price : 3685.60500  (index 35135, unix 1797397200)
  detected_unix     : 1797399600  (bar index 35143)
  confirmed         : True
  break_price       : 3683.46400
  break_index       : 35143
  break_unix        : 1797399600
  break_distance_atr: 0.531
  atr_at_break      : 4.0349
2026-12-16 00:45:04  ─── MSSDetected  XAUUSDm 15m  unix=1797399000  trace=
  direction         : bearish
  reference_price   : 3691.93500  (index 11711, unix 1797395400)
  trigger_price     : 3694.19400  (index 11714, unix 1797398100)
  break_level_price : 3683.89600  (index 11712, unix 1797396300)
  detected_unix     : 1797398100  (bar index 11714)
  confirmed         : False
"""