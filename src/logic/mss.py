# src/logic/mss.py
"""
Market Structure Shift (MSS) — 4-step pattern, price-based.

THE PATTERN (bullish shift, down → up):
    ① reference low  L1   (an earlier confirmed swing low)
    ② break target  H1   (the MOST RECENT swing high BEFORE the trigger low)
    ③ trigger low   L2   (a later swing low BELOW L1 — the "sweep")
    ④ price CLOSES above H1 (+ ATR buffer)  →  BULLISH MSS CONFIRMED

THE PATTERN (bearish shift, up → down):
    ① reference high H1   (an earlier confirmed swing high)
    ② break target  L1   (the MOST RECENT swing low BEFORE the trigger high)
    ③ trigger high  H2   (a later swing high ABOVE H1 — the "sweep")
    ④ price CLOSES below L1 (− ATR buffer)  →  BEARISH MSS CONFIRMED

KEY INSIGHT — TARGET IS ASSIGNED RETROACTIVELY:
    At the moment a swing forms, we don't know it will be a break target.
    It becomes the target only AFTER a later swing sweeps an earlier reference.
    The target is the most recent opposite swing immediately before the sweep.

SWEEP ≠ MSS:
    Taking out the reference low/high is a SETUP, not a shift.
    The shift is confirmed only by a CLOSE through the break target.

TWO STRUCTURE LEVELS — INTERNAL vs EXTERNAL:
    When price makes multiple sweeps in the same direction, EACH prior
    reference that gets swept creates a candidate at its own scale.

    L60 → H100 → L55 → H85 → L50

    Sweep of 55 (L55 < L60): reference=60, target=100 → EXTERNAL MSS
    Sweep of 50 (L50 < L55): reference=55, target=85  → INTERNAL MSS

    The external MSS is the larger structural break (a close above 100
    fully reverses the down move). The internal MSS is the smaller one
    (a close above 85 shows the immediate selling sequence failed).

TWO-STAGE EVENTS:
    • CandidateMSS (confirmed=False) — the sweep happened, break level
       known, waiting for confirmation. Emitted on the trigger bar close.
    • MSSConfirmed (confirmed=True) — a later bar closed past the break
       level. Emitted on the break bar close.

    Both carry the same reference_/trigger_/break_level_ fields. The
    confirmed flag + break_* fields distinguish them.

CANDIDATE LIFECYCLE:
    A candidate is created when a trigger swing closes. It stays PENDING
    until either:
        • a bar closes past its break level → confirmed
        • max_confirm_bars pass without a break → expired
    This prevents a very old sweep from being "confirmed" much later by
    unrelated price movement.

EXPIRY:
    max_confirm_bars — per-TF bar window (default via MAX_CONFIRM_BARS_BY_TF).
    If a candidate has not confirmed after this many bars, it is dropped.

COMPRESSED SWINGS — THE STRUCTURE INPUT:
    The compressed swing list is strictly alternating (same-type adjacency
    is collapsed to the extreme). That makes "nearest prior swing" always
    meaningful — no duplicate same-type noise. measure() reads
    result.compressed when available, falling back to result.nodes.

DISPLACEMENT FILTER (optional):
    In addition to the ATR break buffer, require the confirming candle's
    body to be ≥ min_body_atr × ATR (a "displacement" candle). Off by
    default — set min_body_atr > 0 to enable.

CONFIG:
    min_break_atr  = 0.5    break must exceed level by ≥ 0.5 × ATR
    atr_period     = 14     Wilder's ATR period
    max_confirm_bars       per-TF expiry window (MAX_CONFIRM_BARS_BY_TF)
    min_body_atr   = 0.0    optional displacement filter (0 = disabled)

THE API:
    from src.logic.mss import measure
    result = measure(bars, fractal_result)   # FractalResult or FullFractalResult
    # result.candidates — candidate MSS (confirmed=False)
    # result.confirmed  — confirmed MSS (confirmed=True)
    # result.expired    — expired candidates (no break within window)
    # result.latest     — most recent event (any stage)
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
DEFAULT_MIN_BODY_ATR  = 0.0          # 0 = displacement filter disabled

# Per-TF expiry window — how many bars a candidate stays pending.
# Scales with TF: 1m → 20 bars (20 min), 1h → 8 bars (8 hours), etc.
MAX_CONFIRM_BARS_BY_TF: dict[str, int] = {
    "1m":  20,
    "5m":  20,
    "15m": 15,
    "1h":  8,
    "4h":  6,
    "D":   4,
}
DEFAULT_MAX_CONFIRM_BARS = 20

# Per-TF minimum gap (bars) between reference swing and trigger swing.
# Filters out "same-bar-ish" sweeps that are noise, not structure.
MIN_REFERENCE_GAP_BY_TF: dict[str, int] = {
    "1m":  5,
    "5m":  5,
    "15m": 3,
    "1h":  3,
    "4h":  2,
    "D":   1,
}
DEFAULT_MIN_REFERENCE_GAP = 3


# ── output shapes ──────────────────────────────────────────────────
@dataclass(frozen=True, slots=True)
class MSSEvent:
    """
    One MSS observation — candidate or confirmed.

    Same reference_/trigger_/break_level_ fields for both stages.
    confirmed=True means a later bar closed past the break level.

    structure_level: "internal" or "external".
        external — break of the larger target (from an older swept reference)
        internal — break of the smaller target (from the newest swept reference)
    """
    # identity
    symbol: str
    tf: str
    direction: str              # "bullish" | "bearish"
    structure_level: str        # "internal" | "external"

    # reference — the swept swing
    reference_price: float
    reference_index: int
    reference_unix: int

    # trigger — the sweep swing (LL / HH)
    trigger_price: float
    trigger_index: int
    trigger_unix: int

    # break level — the target swing (closest opposite before the trigger)
    break_level_price: float
    break_level_index: int
    break_level_unix: int

    # detection time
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
    body_atr: Optional[float] = None      # |close − open| / ATR at break bar

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "tf": self.tf,
            "direction": self.direction,
            "structure_level": self.structure_level,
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
            "body_atr": round(self.body_atr, 3) if self.body_atr is not None else None,
        }


@dataclass(frozen=True, slots=True)
class MSSResult:
    """Snapshot of everything the MSS detector found in this scan."""
    symbol: str
    tf: str
    as_of_unix: int
    events: list[MSSEvent]           # all emitted events, sorted by detected_unix
    latest: Optional[MSSEvent]
    last_high: Optional[FractalNode]
    last_low: Optional[FractalNode]
    expired_count: int = 0           # candidates that expired in this scan

    @property
    def candidates(self) -> list[MSSEvent]:
        return [e for e in self.events if not e.confirmed]

    @property
    def confirmed(self) -> list[MSSEvent]:
        return [e for e in self.events if e.confirmed]

    @property
    def detected(self) -> bool:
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
            "expired_count": self.expired_count,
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


def _last_of_type(nodes, swing_type: str):
    """Most recent node of `swing_type` — works for FractalNode or CompressedSwing."""
    for nd in reversed(nodes):
        if nd.swing_type == swing_type:
            return nd
    return None


def _structure_nodes(result) -> list:
    """
    The structure input for MSS.

    Prefer `result.compressed` (strictly alternating — no same-type noise).
    Fall back to `result.nodes` if compressed isn't available.
    Works for FractalResult (has .nodes) and FullFractalResult
    (has .nodes and .compressed).
    """
    compressed = getattr(result, "compressed", None)
    if compressed:
        return list(compressed)
    return list(result.nodes)


def _find_prev_same_type(nodes, start_idx: int, swing_type: str):
    """Walk backwards from start_idx to find the nearest node of `swing_type`."""
    for j in range(start_idx - 1, -1, -1):
        if nodes[j].swing_type == swing_type:
            return nodes[j]
    return None


def _find_last_opposite_between(nodes, start_index: int, end_index: int,
                                swing_type: str):
    """
    The swing node of `swing_type` with the highest index strictly between
    start_index and end_index. This is the break target — the most recent
    opposite swing before the trigger.
    """
    best = None
    for nd in nodes:
        if nd.swing_type != swing_type:
            continue
        if not (start_index < nd.index < end_index):
            continue
        if best is None or nd.index > best.index:
            best = nd
    return best


def _all_prior_same_type(nodes, start_idx: int, swing_type: str) -> list:
    """
    All nodes of `swing_type` before start_idx, most recent first.

    Used to detect BOTH internal and external candidates: each prior
    same-type swing that the trigger beats creates a candidate at its
    own scale (reference = that swing, break target = the most recent
    opposite swing before the trigger that came after the reference).
    """
    out = []
    for j in range(start_idx - 1, -1, -1):
        if nodes[j].swing_type == swing_type:
            out.append(nodes[j])
    return out


def _expiry_bars(tf: str) -> int:
    return MAX_CONFIRM_BARS_BY_TF.get(tf, DEFAULT_MAX_CONFIRM_BARS)


def _min_ref_gap(tf: str) -> int:
    return MIN_REFERENCE_GAP_BY_TF.get(tf, DEFAULT_MIN_REFERENCE_GAP)


# ── candidate builder ──────────────────────────────────────────────
def _build_candidate(
    *, symbol: str, tf: str, direction: str, structure_level: str,
    ref, trigger, target,
) -> MSSEvent:
    return MSSEvent(
        symbol=symbol, tf=tf, direction=direction,
        structure_level=structure_level,
        reference_price=ref.price,
        reference_index=int(ref.index),
        reference_unix=int(ref.unix_time),
        trigger_price=trigger.price,
        trigger_index=int(trigger.index),
        trigger_unix=int(trigger.unix_time),
        break_level_price=target.price,
        break_level_index=int(target.index),
        break_level_unix=int(target.unix_time),
        detected_unix=int(trigger.unix_time),
        detected_index=int(trigger.index),
        confirmed=False,
    )


# ── THE API ────────────────────────────────────────────────────────
def measure(
    bars: Sequence[Candle],
    result,
    *,
    min_break_atr: float = DEFAULT_MIN_BREAK_ATR,
    atr_period: int = DEFAULT_ATR_PERIOD,
    min_body_atr: float = DEFAULT_MIN_BODY_ATR,
    max_confirm_bars: Optional[int] = None,
    verbose: bool = True,
) -> Optional[MSSResult]:
    """
    Detect the MSS pattern in `bars` using `result`'s structure nodes.

    `result` may be FractalResult or FullFractalResult. Prefers
    `result.compressed` (strictly alternating swings) over `.nodes`.

    For each trigger swing (LL for bullish, HH for bearish), iterates ALL
    prior same-type swings it beats — each produces a candidate at its own
    scale (internal / external). Each candidate is then confirmed or
    expired within max_confirm_bars (per-TF default).
    """
    nodes = _structure_nodes(result)
    if not nodes or not bars:
        if verbose:
            log.debug("MSS skipped — no nodes or no bars  nodes=%d bars=%d",
                      len(nodes), len(bars))
        return None

    pos_of = _index_to_pos(bars)
    n = len(bars)
    as_of = int(bars[-1].unix_time)
    symbol = bars[-1].symbol
    tf = bars[-1].timeframe

    expiry_bars = (max_confirm_bars if max_confirm_bars is not None
                   else _expiry_bars(tf))
    min_gap = _min_ref_gap(tf)

    # Precompute ATR per bar position — one pass, used by every forward scan.
    atrs = [_atr_at(bars, j, atr_period) for j in range(n)]

    if verbose:
        log.debug(
            "MSS scan start  %s %s  bars=%d  nodes=%d  min_break_atr=%.2f  "
            "atr_period=%d  expiry_bars=%d  min_ref_gap=%d  min_body_atr=%.2f",
            symbol, tf, n, len(nodes), min_break_atr, atr_period,
            expiry_bars, min_gap, min_body_atr,
        )

    events: list[MSSEvent] = []
    expired_count = 0

    # ══════════════════════════════════════════════════════════════
    # BULLISH SHIFT — trigger low sweeps prior low(s), break target is
    # the closest swing high before the trigger (per reference).
    # ══════════════════════════════════════════════════════════════
    for i, trigger in enumerate(nodes):
        if trigger.swing_type != "swing_low":
            continue

        # Every prior swing low that the trigger beats → its own candidate
        prior_lows = _all_prior_same_type(nodes, i, "swing_low")
        for rank, ref_low in enumerate(prior_lows):
            if not (trigger.price < ref_low.price):
                continue
            # Min reference gap filter — structural, not same-bar noise
            if (trigger.index - ref_low.index) < min_gap:
                continue

            # Break target — closest swing high strictly between ref and trigger
            broken_high = _find_last_opposite_between(
                nodes, start_index=ref_low.index, end_index=trigger.index,
                swing_type="swing_high",
            )
            if broken_high is None:
                continue

            # structure level: rank 0 (nearest prior low) = internal,
            # rank ≥ 1 (older/larger swept low) = external
            level = "internal" if rank == 0 else "external"

            if verbose:
                log.debug(
                    "  BULL pattern ✓  [%s]  L1=%d @%.2f → H1=%d @%.2f → "
                    "L2=%d @%.2f (LL)",
                    level, ref_low.index, ref_low.price,
                    broken_high.index, broken_high.price,
                    trigger.index, trigger.price,
                )

            # Emit candidate
            events.append(_build_candidate(
                symbol=symbol, tf=tf, direction="bullish",
                structure_level=level,
                ref=ref_low, trigger=trigger, target=broken_high,
            ))

            # Forward scan — bounded by expiry_bars from the trigger
            trig_pos = pos_of.get(int(trigger.index))
            if trig_pos is None:
                continue

            confirmed = False
            for j in range(trig_pos + 1, min(n, trig_pos + 1 + expiry_bars)):
                atr = atrs[j]
                if atr <= 0.0:
                    continue
                thr = broken_high.price + min_break_atr * atr
                c = bars[j]
                if c.close > thr:
                    # Optional displacement filter — body size
                    body_atr = abs(c.close - c.open) / atr
                    if min_body_atr > 0.0 and body_atr < min_body_atr:
                        continue
                    dist = float(c.close - broken_high.price)
                    dist_atr = float(dist / atr)

                    events.append(MSSEvent(
                        symbol=symbol, tf=tf, direction="bullish",
                        structure_level=level,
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
                        body_atr=float(body_atr),
                    ))

                    if verbose:
                        log.debug(
                            "    BULL BREAK CONFIRMED  idx=%d  close=%.2f  "
                            "level=%.2f  (+%.2f = %.2f×ATR)  body=%.2f×ATR",
                            c.index, c.close, broken_high.price,
                            dist, dist_atr, body_atr,
                        )
                    confirmed = True
                    break
            if not confirmed:
                expired_count += 1

    # ══════════════════════════════════════════════════════════════
    # BEARISH SHIFT — mirror.
    # ══════════════════════════════════════════════════════════════
    for i, trigger in enumerate(nodes):
        if trigger.swing_type != "swing_high":
            continue

        prior_highs = _all_prior_same_type(nodes, i, "swing_high")
        for rank, ref_high in enumerate(prior_highs):
            if not (trigger.price > ref_high.price):
                continue
            if (trigger.index - ref_high.index) < min_gap:
                continue

            broken_low = _find_last_opposite_between(
                nodes, start_index=ref_high.index, end_index=trigger.index,
                swing_type="swing_low",
            )
            if broken_low is None:
                continue

            level = "internal" if rank == 0 else "external"

            if verbose:
                log.debug(
                    "  BEAR pattern ✓  [%s]  H1=%d @%.2f → L1=%d @%.2f → "
                    "H2=%d @%.2f (HH)",
                    level, ref_high.index, ref_high.price,
                    broken_low.index, broken_low.price,
                    trigger.index, trigger.price,
                )

            events.append(_build_candidate(
                symbol=symbol, tf=tf, direction="bearish",
                structure_level=level,
                ref=ref_high, trigger=trigger, target=broken_low,
            ))

            trig_pos = pos_of.get(int(trigger.index))
            if trig_pos is None:
                continue

            confirmed = False
            for j in range(trig_pos + 1, min(n, trig_pos + 1 + expiry_bars)):
                atr = atrs[j]
                if atr <= 0.0:
                    continue
                thr = broken_low.price - min_break_atr * atr
                c = bars[j]
                if c.close < thr:
                    body_atr = abs(c.close - c.open) / atr
                    if min_body_atr > 0.0 and body_atr < min_body_atr:
                        continue
                    dist = float(broken_low.price - c.close)
                    dist_atr = float(dist / atr)

                    events.append(MSSEvent(
                        symbol=symbol, tf=tf, direction="bearish",
                        structure_level=level,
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
                        body_atr=float(body_atr),
                    ))

                    if verbose:
                        log.debug(
                            "    BEAR BREAK CONFIRMED  idx=%d  close=%.2f  "
                            "level=%.2f  (-%.2f = %.2f×ATR)  body=%.2f×ATR",
                            c.index, c.close, broken_low.price,
                            dist, dist_atr, body_atr,
                        )
                    confirmed = True
                    break
            if not confirmed:
                expired_count += 1

    # ══════════════════════════════════════════════════════════════
    # RESULT
    # ══════════════════════════════════════════════════════════════
    events.sort(key=lambda e: (e.detected_unix, e.detected_index))
    latest = events[-1] if events else None

    last_high = _last_of_type(nodes, "swing_high")
    last_low = _last_of_type(nodes, "swing_low")

    if verbose:
        n_cand = sum(1 for e in events if not e.confirmed)
        n_conf = sum(1 for e in events if e.confirmed)
        log.debug(
            "MSS scan done  %s %s  events=%d (candidates=%d confirmed=%d "
            "expired=%d)  latest=%s",
            symbol, tf, len(events), n_cand, n_conf, expired_count,
            (latest.direction + " " +
             ("confirmed" if latest.confirmed else "candidate"))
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
        expired_count=expired_count,
    )


__all__ = [
    "MSSEvent", "MSSResult", "measure",
    "DEFAULT_MIN_BREAK_ATR", "DEFAULT_ATR_PERIOD", "DEFAULT_MIN_BODY_ATR",
    "MAX_CONFIRM_BARS_BY_TF", "DEFAULT_MAX_CONFIRM_BARS",
    "MIN_REFERENCE_GAP_BY_TF", "DEFAULT_MIN_REFERENCE_GAP",
]

# MSS Tracker — New Ideas to Explore

## Main goal

Change MSS from a function that repeatedly scans all historical candles into a **forward-moving tracker**.

The tracker should process information only as time moves forward.

At time `t`, it may use:

```text
- candles that have already closed by time t;
- swings already confirmed by the fractal logic;
- legs already confirmed by the leg logic;
- MSS candidates already created earlier.
```

It must not use future candles or future swing confirmations.

---

# Why change the current MSS logic

The current MSS function repeatedly scans:

```text
all previous swings
all possible lower lows / higher highs
all later candles after each trigger
```

During six-month catch-up, this happens repeatedly as each new candle is processed.

Example:

```text
At candle 100: scan candles 1–100.
At candle 101: scan candles 1–101 again.
At candle 102: scan candles 1–102 again.
```

This is correct for time safety, but slow because most old work is repeated.

The new tracker should remember what it found earlier.

```text
New candle arrives:
    process only the new candle and any newly confirmed swings.

Do not restart the full MSS scan.
```

---

# Main architecture

```text
Closed candle at time t
        ↓
Fractal logic confirms any new swing nodes
        ↓
Compressed swing list is updated
        ↓
Leg tracker provides current direction context, if available
        ↓
MSS tracker:
    - sees newly confirmed swings;
    - creates new MSS candidates;
    - checks old pending candidates against the current close;
    - confirms or expires candidates.
```

The MSS tracker should not detect or label fractals itself.

```text
fractals.py:
    detects swings;
    labels HH, HL, LH, and LL;
    creates compressed swings.

mss.py:
    consumes confirmed swings;
    creates and tracks MSS candidates;
    emits events.
```

---

# Use compressed swings

Use the compressed swing list as the MSS input:

```python
fractal_result = analyze_full(bars, verbose=False)

swings = fractal_result.compressed
```

Compressed swings are better because they create a cleaner alternating structure:

```text
high → low → high → low → high
```

instead of a noisy raw sequence that could contain repeated highs or repeated lows.

Example:

```text
Raw swings:
high 100 → low 60 → low 55 → high 80

Compressed swings:
high 100 → low 55 → high 80
```

The MSS tracker should store a limited nearby list, such as the latest 50 confirmed compressed swings.

---

# The new MSS candidate concept

A lower low or higher high does not immediately prove a reversal.

It creates an **MSS candidate**.

The tracker then watches later candles to see whether price breaks the required opposing swing level.

Candidate states:

```text
pending
confirmed
expired
```

Suggested event types:

```text
candidate_created
confirmed
expired
```

---

# Bullish MSS: internal/local example

Assume the market is moving down.

```text
Index 10: swing high = 100
Index 14: swing low  = 60
Index 18: swing high = 80
Index 22: swing low  = 50
Index 26: swing high = 70
Index 30: swing low  = 30
```

Sequence:

```text
H100 → L60 → H80 → L50 → H70 → L30
```

At index `30`:

```text
Previous low: 50
Latest high:  70
New low:      30
```

Because:

```text
30 < 50
```

price made a lower low.

Create a pending bullish candidate:

```text
reference low: 50
trigger low: 30
break target: 70
created at: when the low at 30 becomes confirmed
expiry: seven days after candidate creation
```

Then watch only new candle closes:

```text
Close 45 → still waiting
Close 55 → still waiting
Close 68 → still waiting
Close 72 → above 70
```

Result:

```text
Bullish internal MSS confirmed.
```

---

# Bearish MSS: internal/local example

Assume the market is moving up.

```text
Index 10: swing low  = 30
Index 14: swing high = 60
Index 18: swing low  = 45
Index 22: swing high = 70
Index 26: swing low  = 50
Index 30: swing high = 100
```

Sequence:

```text
L30 → H60 → L45 → H70 → L50 → H100
```

At index `30`:

```text
Previous high: 70
Latest low:     50
New high:      100
```

Because:

```text
100 > 70
```

price made a higher high.

Create a pending bearish candidate:

```text
reference high: 70
trigger high: 100
break target: 50
created at: when the high at 100 becomes confirmed
expiry: seven days after candidate creation
```

Then watch new closes:

```text
Close 65 → still waiting
Close 55 → still waiting
Close 48 → below 50
```

Result:

```text
Bearish internal MSS confirmed.
```

---

# Seven-day confirmation window

For now, remove ATR from MSS confirmation.

Use a time-based expiry that works consistently across all timeframes.

```python
DEFAULT_CONFIRMATION_WINDOW_S = 7 * 24 * 60 * 60
```

That equals:

```text
604,800 seconds
```

A candidate is valid for seven days after it becomes known.

Example:

```text
Candidate created at Unix time 1,000,000.
Expiry:
1,000,000 + 604,800 = 1,604,800.
```

Rules:

```text
Bullish:
    confirm if a candle closes above target high before expiry.

Bearish:
    confirm if a candle closes below target low before expiry.

If the expiry time is reached first:
    emit expired event.
```

Use candidate creation time—not only the original swing candle time—because a fractal swing may become known one or more candles after it occurs.

---

# Internal and external structure levels

The future tracker should support both a smaller local shift and a larger market shift.

## Internal MSS

An internal MSS is the nearest structure break after the newest lower low or higher high.

Example:

```text
L60 → H100 → L55 → H85 → L50
```

For the newest sequence:

```text
Reference low: 55
Trigger low: 50
Target high: 85
```

Result:

```text
Close above 85 = internal bullish MSS.
```

This may show the immediate selling move is weakening.

---

## External MSS

An external MSS is a break of the larger target associated with the earlier sweep.

Using the same sequence:

```text
L60 → H100 → L55 → H85 → L50
```

Use:

```text
Reference low: 60
First sweep: 55
Latest low: 50
Larger target high: 100
```

Result:

```text
Close above 100 = external bullish MSS.
```

This is stronger evidence that the broader bearish structure has changed.

---

# Recommended first version

Start with **internal MSS only**.

This is simpler, fast, and easy to validate.

For a new confirmed lower low:

```text
previous same-type low = reference low
latest opposite swing high = target
new low = trigger

if trigger low < reference low:
    create bullish internal candidate
```

For a new confirmed higher high:

```text
previous same-type high = reference high
latest opposite swing low = target
new high = trigger

if trigger high > reference high:
    create bearish internal candidate
```

At each later candle:

```text
bullish candidate:
    confirm when close > target high

bearish candidate:
    confirm when close < target low
```

After internal MSS works reliably, add external candidates.

---

# Use leg information as context, not as the MSS level

A confirmed leg tells the tracker which direction the market has been moving.

Example:

```text
Confirmed leg:
direction = down
start = 100
end = 30
```

This means:

```text
Market has been moving down.
Watch primarily for a bullish MSS.
```

But the leg alone should not determine the exact break target.

The swing list still determines the level:

```text
Down leg: 100 → 30
Latest swing high before low 30: 70

Bullish MSS target:
70
```

Simple rule:

```text
Leg = direction context.
Swings = actual MSS reference and target levels.
```

---

# Candidate replacement and duplicate control

The tracker should not create unlimited candidates.

For the first version, keep only one pending internal candidate per direction:

```text
one bullish internal candidate
one bearish internal candidate
```

Example:

```text
New lower low at 50:
    bullish candidate target = 85.

Later lower low at 40:
    replace the old bullish candidate with the new local candidate.
    new target = the latest high before 40.
```

The replaced candidate can emit:

```text
candidate_replaced
```

or:

```text
invalidated
```

This keeps the tracker small and reflects the newest market structure.

External candidates can be added later as a separate single active candidate per direction.

---

# Suggested data held by an MSS candidate

```text
direction:
    bullish or bearish

structure_level:
    internal or external

status:
    pending, confirmed, expired, invalidated

reference swing:
    low for bullish / high for bearish

trigger swing:
    lower low for bullish / higher high for bearish

target swing:
    high for bullish / low for bearish

created index and Unix time:
    when the candidate became known

expiry index and Unix time:
    normally candidate creation plus seven days

confirmation index and Unix time:
    populated after confirmation

confirmation close:
    populated after confirmation
```

All swing references should retain:

```text
price
candle index
Unix time
swing type
```

---

# Time-safe rules

At every time `t`:

```text
Use only closed candles at or before t.
Use only swings confirmed at or before t.
Do not use future candles to identify a swing.
Do not use future highs/lows to select an MSS target.
```

The tracker receives a current list of fractals/compressed swings. It only adds swings that were not already seen.

A simple swing identity is:

```python
(swing.index, swing.swing_type)
```

---

# Simple tracker interface

The new tracker should look similar to the consolidation tracker:

```python
tracker = MSSTracker(
    symbol="XAUUSDm",
    tf="15m",
    confirmation_window_s=7 * 24 * 60 * 60,
)

events = tracker.on_bar(
    bar=current_closed_bar,
    swings=fractal_result.compressed,
)
```

The call should return only events that happened on that bar:

```text
candidate_created
candidate_replaced
confirmed
expired
```

---

# Performance benefit

Old method:

```text
For every new candle:
    scan all old swings;
    scan all old candle history;
    rediscover old MSS events.
```

New tracker:

```text
For every new candle:
    add newly confirmed swings;
    check a small number of active candidates;
    emit event only if state changed.
```

This preserves the no-future-data rule while eliminating repeated scans of the same six months of history.



