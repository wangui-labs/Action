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






# Market Structure Shift (MSS) — Updated Logic Summary

## Purpose

The MSS logic is used to identify when the market may be changing direction.

For a **bullish market shift**, price was moving down, takes a prior low, then later proves strength by closing above an important swing high.

For a **bearish market shift**, price was moving up, takes a prior high, then later proves weakness by closing below an important swing low.

The low/high being swept alone is **not** a market shift. The market shift is confirmed only after price closes through the opposite swing level.

---

# Core bullish MSS pattern

The bullish pattern is:

```text
Earlier swing low
→ several alternating swings may occur
→ most recent swing high before the low is taken
→ price trades below the earlier swing low
→ price later closes above that selected swing high
→ bullish MSS confirmed
```

Example:

```text
Index 10: swing low  = 60
Index 14: swing high = 75
Index 16: swing low  = 64
Index 18: swing high = 85
Index 20: swing low  = 63
Index 22: swing high = 100
Index 26: swing low  = 50
Index 30: candle closes at 104
```

Sequence:

```text
L60 → H75 → L64 → H85 → L63 → H100 → L50 → close 104
```

Interpretation:

```text
1. The market had an earlier swing low at 60.
2. Other highs and lows formed after it.
3. A swing high formed at 100.
4. Price later traded below 60 and formed a lower low at 50.
5. The high at 100 is now identified as the latest swing high before the low at 60 was taken.
6. Price closes above 100.
7. This confirms a bullish MSS.
```

Important point:

> At the time the high at index 22 forms, we do not know it will become the important MSS break level. It becomes important only after price later trades below the earlier swing low.

---

# Core bearish MSS pattern

The bearish pattern is the opposite:

```text
Earlier swing high
→ several alternating swings may occur
→ most recent swing low before the high is taken
→ price trades above the earlier swing high
→ price later closes below that selected swing low
→ bearish MSS confirmed
```

Example:

```text
Index 10: swing high = 100
Index 14: swing low  = 85
Index 16: swing high = 96
Index 18: swing low  = 80
Index 20: swing high = 98
Index 22: swing low  = 70
Index 26: swing high = 105
Index 30: candle closes at 66
```

Sequence:

```text
H100 → L85 → H96 → L80 → H98 → L70 → H105 → close 66
```

Interpretation:

```text
1. The market had an earlier swing high at 100.
2. Other highs and lows formed after it.
3. A swing low formed at 70.
4. Price later traded above 100 and formed a higher high at 105.
5. The low at 70 is now identified as the latest swing low before the high at 100 was taken.
6. Price closes below 70.
7. This confirms a bearish MSS.
```

---

# The main MSS rule

For a bullish MSS:

```text
Reference low:
    An earlier confirmed swing low.

Trigger low:
    A later confirmed swing low below the reference low.

Break target:
    The most recent confirmed swing high before the trigger low.

Confirmation:
    A later candle closes above the break target.
```

For a bearish MSS:

```text
Reference high:
    An earlier confirmed swing high.

Trigger high:
    A later confirmed swing high above the reference high.

Break target:
    The most recent confirmed swing low before the trigger high.

Confirmation:
    A later candle closes below the break target.
```

---

# Use price, not only fractal labels

The logic should compare actual swing prices rather than rely only on labels such as:

```text
HH = higher high
HL = higher low
LH = lower high
LL = lower low
```

For example:

```text
trigger low price < reference low price
```

directly proves that the trigger is a lower low.

Using price comparisons keeps MSS logic independent from future changes to fractal labeling rules.

---

# Keep a nearby swing list

Maintain a rolling list of recent confirmed swings so the analysis can see the current market structure.

Use **compressed swings** from the fractal pipeline as the main list because compression removes repeated same-type noise and leaves an alternating structure sequence.

```python
fractal_result = analyze_full(bars, verbose=False)

nearby_swings = fractal_result.compressed[-20:]
```

Example list:

```text
idx=10  unix=...  swing_low   60
idx=14  unix=...  swing_high  75
idx=16  unix=...  swing_low   64
idx=18  unix=...  swing_high  85
idx=20  unix=...  swing_low   63
idx=22  unix=...  swing_high  100
idx=26  unix=...  swing_low   55
idx=30  unix=...  swing_high  85
idx=34  unix=...  swing_low   50
```

This nearby list should be kept in chronological order and include:

```text
swing index
Unix time
swing type: high or low
price
structure label, when available
```

Raw fractal nodes can still be retained for debugging, but compressed swings are the preferred structure input for MSS detection.

---

# Candidate versus confirmed MSS

A lower low or higher high creates a possible reversal setup, but not a confirmed market shift.

Recommended MSS stages:

```text
candidate
confirmed
expired
```

## Bullish candidate

```text
Reference low: 60
Latest high before the break: 100
Trigger low: 55

55 < 60

Result:
Bullish MSS candidate.
Watch for a close above 100.
```

## Bullish confirmation

```text
Price closes above 100.

Result:
Bullish MSS confirmed.
```

## Candidate expiry

If price does not break the target high within a configured number of bars, expire the setup.

Example:

```text
Trigger low at index 26.
Allow 20 bars for price to close above the break target.
If price does not close above the target by index 46:
    mark candidate as expired.
```

This prevents a very old lower-low setup from being incorrectly confirmed much later by unrelated price movement.

---

# Internal and external MSS

The logic should support two possible structure levels.

## Option A — External MSS: original sweep remains active

Example:

```text
L60 → H100 → L55 → H85 → L50 → close above 100
```

Use:

```text
Reference low: 60
First sweep: 55
Later lower low: 50
External target: 100
```

Interpretation:

```text
The broader bearish structure does not fully fail until price closes above 100.
```

Result:

```text
Close above 100 = external bullish MSS.
```

This is the simplest first MSS version.

---

## Option B — Internal MSS: newest lower-low sequence

Using the same sequence:

```text
L60 → H100 → L55 → H85 → L50
```

The newest local structure is:

```text
Reference low: 55
Recent high: 85
New low: 50
```

Use:

```text
Reference low: 55
Trigger low: 50
Internal target: 85
```

Interpretation:

```text
A close above 85 may show that the immediate selling sequence is failing,
but it does not yet prove that the larger bearish structure has failed.
```

Result:

```text
Close above 85  = internal bullish MSS.
Close above 100 = external bullish MSS.
```

---

# Recommended approach for the first version

Keep both interpretations available in the data, but clearly distinguish them.

```text
Internal MSS:
    Break of the latest nearby opposite swing after the newest lower low.

External MSS:
    Break of the larger/highest-priority target associated with the earlier
    low that was swept.
```

For an initial implementation:

```text
1. Detect and record all valid bullish/bearish MSS candidates.
2. Give each candidate a structure level:
       internal
       external
3. Keep the target price, reference swing, trigger swing, and Unix times.
4. Confirm a candidate only when a candle closes beyond its target.
5. Log both internal and external confirmations separately.
```

---

# Break confirmation

A small close slightly beyond a swing level may be noise.

Use an ATR-based buffer:

```text
Bullish:
    close > target_high + (min_break_atr × ATR)

Bearish:
    close < target_low - (min_break_atr × ATR)
```

Example:

```text
Target high: 100
ATR: 4
min_break_atr: 0.5

Required bullish close:
100 + (0.5 × 4) = 102
```

Results:

```text
Close at 101:
    Not confirmed.

Close at 103:
    Bullish MSS confirmed.
```

This helps ensure the move has enough strength to be treated as a real break.

---

# Optional displacement filter

In addition to the ATR break buffer, a future refinement may require the confirmation candle to have a meaningful body.

Example rule:

```text
abs(close - open) >= 0.5 × ATR
```

This helps separate a strong impulsive break from a small, weak candle that barely closes beyond the level.

This should be optional and tested before it becomes a default requirement.

---

# Important implementation rules

1. **Use only confirmed swings.**  
   A swing should not enter MSS logic until the fractal detector has confirmed it.

2. **Use compressed swings for structure.**  
   Compressed swings produce a cleaner alternating sequence and reduce duplicate/noisy MSS candidates.

3. **Do not decide the break target too early.**  
   A swing high is just a swing high until price takes a prior low. After that lower low occurs, identify the most recent swing high before the lower low as the break target.

4. **Allow alternating swings between the reference and trigger.**  
   The pattern is not limited to three immediate nodes. Several highs and lows may occur before price takes the reference low/high.

5. **Use the most recent opposite swing before the trigger for the immediate target.**  
   For bullish MSS, select the latest swing high that formed before the trigger lower low.  
   For bearish MSS, select the latest swing low that formed before the trigger higher high.

6. **Track candidates separately from confirmations.**  
   A sweep is not an MSS. A close beyond the target confirms the MSS.

7. **Use a maximum confirmation window.**  
   A candidate should expire if the break does not happen within the configured number of bars or Unix-time duration.

8. **Control duplicate events.**  
   One strong candle may break several old levels. For analysis, retain all relevant events if desired; for execution, rank or select only the intended internal/external event.

9. **Preserve index and Unix time.**  
   Every reference swing, trigger swing, target swing, candidate, and confirmation must include both candle index and Unix time for replay and audit.

---

# Suggested MSS candidate data

Each pending MSS candidate should contain:

```text
direction:
    bullish or bearish

structure_level:
    internal or external

reference swing:
    earlier swing low for bullish / earlier swing high for bearish

trigger swing:
    lower low for bullish / higher high for bearish

break target:
    latest high before trigger for bullish /
    latest low before trigger for bearish

candidate creation index and Unix time:
    when the trigger swing became confirmed

expiry index and/or expiry Unix time:
    when the candidate is no longer valid

ATR at creation:
    optional reference value

status:
    pending
    confirmed
    expired
    invalidated
```

A confirmed MSS event should include:

```text
direction
structure level
reference swing price/index/Unix
trigger swing price/index/Unix
break target price/index/Unix
confirmation candle index/Unix
confirmation close
ATR at confirmation
break distance
break distance in ATR
```

---

# Final simple definition

```text
Bullish MSS:

1. Keep a list of confirmed nearby swing highs and swing lows.
2. Price takes an earlier swing low and creates a lower low.
3. Find the most recent swing high before that lower low.
4. Watch for a later candle close above that high, using an ATR buffer.
5. That close confirms a bullish market structure shift.

Bearish MSS:

1. Keep a list of confirmed nearby swing highs and swing lows.
2. Price takes an earlier swing high and creates a higher high.
3. Find the most recent swing low before that higher high.
4. Watch for a later candle close below that low, using an ATR buffer.
5. That close confirms a bearish market structure shift.
```

The key discovery is:

> The target swing high or low is identified only after price takes the earlier reference low or high. The target is the most recent opposite swing immediately before that lower-low or higher-high trigger.


























