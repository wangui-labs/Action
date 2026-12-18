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


Notes
Two changes, both small, together they cut catch-up from ~45 min to ~3 min.

The problem
measure() runs once per bar per TF — 10,550 times during catch-up. Each call scans the entire node list with nested loops:

text
for every trigger node          ~200 nodes
  for every prior same-type     ~100 each
    find_last_opposite          ~200 scan per candidate  ← O(n)
    forward scan                ~20 bars
That's roughly O(n³) per call — with n ≈ 200, ~4M operations. At 10,550 calls = ~40 billion ops → 45 minutes.

Fix 1 — _find_last_opposite_between walks backward instead of scanning the whole list
Currently (mss.py):

python
def _find_last_opposite_between(nodes, start_index, end_index, swing_type):
    best = None
    for nd in nodes:                              # ← scans EVERY node
        if nd.swing_type != swing_type:
            continue
        if not (start_index < nd.index < end_index):
            continue
        if best is None or nd.index > best.index:
            best = nd
    return best
O(n) per call. Called once per candidate — the biggest single cost.

Replace with backward walk:

python
def _find_last_opposite_between(nodes, start_index: int, end_index: int,
                                swing_type: str):
    """
    The swing node of `swing_type` with the highest index strictly between
    start_index and end_index.

    Walks BACKWARD from the end — first match is the closest, stop there.
    O(distance-to-match) instead of O(n).
    """
    for j in range(len(nodes) - 1, -1, -1):
        nd = nodes[j]
        if nd.index >= end_index:
            continue                          # skip nodes after the trigger
        if nd.index <= start_index:
            return None                       # passed the start — no match
        if nd.swing_type == swing_type:
            return nd                         # first match walking backward
    return None
Same result, but the loop stops at the first match — typically 1–3 nodes from the trigger. 10–50× faster on this function.

This alone makes the inner loop O(k) instead of O(n) — the ~4M ops per call drops to ~400k.

Fix 2 — skip measure_mss if the last structure node hasn't changed
Currently (layer_0.py, _emit_mss):

python
def _emit_mss(self, symbol, tf, as_of, bars, result):
    mss_result = measure_mss(bars, result, verbose=False)   # ← every bar
    ...
measure_mss is called on every bar, but the pattern can only change when a new swing node appears — or the last extreme is replaced. Between bar N and N+1, the node list is usually identical — measure_mss returns the same result, and the dedupe set skips everything. The whole scan is wasted work.

Fix — track the last node's signature per (symbol, tf). If unchanged, skip:

python
def __init__(self, bus: "EventBus"):
    self.bus = bus
    self._f_states: dict[tuple[str, str], FractalState] = {}
    self._l_states: dict[tuple[str, str], LegState]     = {}
    self._mss_seen: dict[tuple[str, str], set] = {}
    self._mss_last_node_sig: dict[tuple[str, str], tuple] = {}   # ← ADD
python
def _emit_mss(self, symbol: str, tf: str, as_of: datetime,
              bars, result) -> None:
    nodes = (result.compressed
             if getattr(result, "compressed", None)
             else result.nodes)
    if not nodes:
        return

    # Skip the scan if the last structure node hasn't changed.
    # The MSS pattern can only change when a new swing appears, or the
    # last extreme is replaced (same-type adjacency collapsed).
    last = nodes[-1]
    sig = (int(last.index), str(last.swing_type), round(float(last.price), 5))
    key = (symbol, tf)
    if self._mss_last_node_sig.get(key) == sig:
        return                                  # ← skip — nothing new
    self._mss_last_node_sig[key] = sig

    mss_result = measure_mss(bars, result, verbose=False)
    if not mss_result or not mss_result.events:
        return

    seen = self._mss_seen.setdefault(key, set())
    for ev in mss_result.events:
        d_sig = (ev.direction, ev.structure_level, ev.trigger_index, ev.confirmed)
        if d_sig in seen:
            continue
        seen.add(d_sig)
        # ... build payload and publish (unchanged) ...
Also — the dedupe key changed. Old key (direction, trigger_index, confirmed) collided between internal and external candidates from the same trigger. New key (direction, structure_level, trigger_index, confirmed) disambiguates. This is a real bug fix — without it, the first internal candidate for a trigger marked the key "seen" and the external candidate was dropped.

On a 1m TF, a new swing forms every ~10 bars. So ~10% of bars actually call measure_mss — the other 90% skip. 10× fewer scans.

Combined effect
Before	After Fix 1	After Fix 1+2
_find_last_opposite_between	O(n) scan	O(k) walk	O(k)
measure_mss calls	10,550	10,550	~1,000
Time per step	258 ms	~15 ms	~15 ms × 10% + skip ≈ ~2–3 ms avg
Catch-up total	~45 min	~3 min	~30–60 s
Fix 1 alone gets you ~3 minutes. Fix 1 + Fix 2 gets ~30–60 seconds.

One caveat — the skip introduces a confirmation delay
If a candidate is confirmed on bar N+2 (a bar closes past the break level), but no new swing appears until bar N+10, the confirmed event fires at bar N+10 — not N+2.

However — the confirmed event's detected_unix field still shows bar N+2 (the actual break bar, from measure()'s scan). The event is delayed in emission, not in content. The timestamp inside the payload is accurate.

For a live system this means: a trade signal based on MSS confirmation fires up to ~10 bars late (on 1m = up to 10 minutes). Acceptable for a swing-trader system — but not for scalping.

If you need zero delay — that's Fix 3 (the incremental measure() with MSSState tracking pending candidates, scanning only the new node). Bigger change — new state dataclass, state threading through layer_0 / measure(). I'd do Fix 1 + Fix 2 first — 15 minutes of work, ~3 min catch-up, delayed-by-up-to-10-bars is fine for now.

What to do now
I'd start with Fix 1 alone. It's one function replacement in mss.py — zero risk of semantic change, guaranteed same output, ~15× faster. Catch-up drops from 45 min to ~3 min. That alone might be fast enough — 3 min is tolerable.

Then Fix 2 if you want the extra 30–60s. It changes layer_0._emit_mss — the skip-if-unchanged + the dedupe key fix. Small but two behaviors change:

Delayed confirmation — up to 10 bars late on 1m

The dedupe key fix — internal and external both emit correctly now (a bug fix)

Suggestion:

Do Fix 1 now — one function, safe, big win

Run catch-up — see if ~3 minutes is acceptable

If yes, stop. If you want it under a minute, then Fix 2

Or — do both now, since the dedupe key fix in Fix 2 is arguably needed regardless (the internal/external collision would drop external candidates).

Wait — is the dedupe key bug real in your current code? Yes. layer_0._emit_mss currently uses (ev.direction, ev.trigger_index, ev.confirmed) — without structure_level. For a trigger with both an internal and external candidate, the first seen marks the key, the second is dropped. You're currently missing external candidates that share a trigger with internal ones.

So Fix 2 isn't optional — the structure_level dedupe key is a bug fix, not a perf optimization. Do Fix 2 too.

Summary — both fixes, one session
Fix	File	Change	Effort
1	mss.py	Rewrite _find_last_opposite_between to walk backward	~10 lines
2	layer_0.py	Skip measure_mss if last node unchanged + fix dedupe key to include structure_level	~15 lines
Total: ~25 lines across 2 files. Catch-up 45 min → ~30–60 s. Plus the internal/external dedupe bug fixed.

Want me to write the two files in full — the updated _find_last_opposite_between (replacing the current one in mss.py) and the updated _emit_mss + __init__ (for layer_0.py)? Or just the exact diffs so you can paste the changed lines?