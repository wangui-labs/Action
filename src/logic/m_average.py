# src/logic/m_average.py
"""
Moving average trend measurement — single entry point.

DESIGN — Option A (crossover-only), spec "MA weighted scoring"
───────────────────────────────────────────────────────────────
Level A (per-TF)  : Dᵢ ∈ {−1, 0, +1} from Fast MA vs Slow MA
                    +1  fast above slow by ≥ NEUTRAL_GAP·ATR
                    −1  fast below slow by ≥ NEUTRAL_GAP·ATR
                     0  gap < NEUTRAL_GAP·ATR (dead zone)
                        or insufficient bars

Level B (combined): S = Σ Wᵢ · Dᵢ           (weighted score, −1…+1)
                    banded by ±0.30 / ±0.70

Confidence
──────────
`confidence` is NOT |S|. |S| is vote agreement. Confidence is a
multiplicative blend of three independent qualities:

    agreement  = |S|                              (how unanimous)
    strength   = mean(|gap|/ATR) over voting TFs  (how decisive)
    freshness  = decay if same direction too long (how current)

    confidence = agreement × strength × freshness

This makes `confidence = 1.0` require unanimity AND strong gaps AND
a fresh direction — not just unanimity.

ATR normalization
─────────────────
The per-TF cross vote uses the gap between fast and slow MA divided
by ATR(14) on that TF. A gap of NEUTRAL_GAP × ATR or less is treated
as noise and votes 0. This makes Dᵢ comparable across timeframes and
volatility regimes.

`cross` remains the raw +1/−1 sign of (fast − slow) for backward
compatibility (ma_cross_events still uses it). The vote that feeds S
is a NEW field: TFState.direction.

Weights (configurable, must sum to 1.0):
    D=0.30  4h=0.25  1h=0.20  15m=0.12  5m=0.08  1m=0.05

A snapshot exposes BOTH levels:
    snap.per_tf[tf].direction     → Level A vote (feeds S)
    snap.per_tf[tf].cross         → raw crossover sign (logging)
    snap.weighted_score           → Level B signed score S
    snap.direction / .confidence  → banded classification + real confidence
    snap.band                     → spec label ("strong-bull" etc.)

analysis.py calls ONE function:

    from src.logic.m_average import measure
    snap = measure(windows, symbol)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional, Sequence

import numpy as np


# ── types ──────────────────────────────────────────────────────────
PriceSrc  = Literal["open", "close", "hl2", "hlc3", "ohlc4", "wclose"]
MAType    = Literal["sma", "ema", "wma", "hma", "kama", "adaptive"]
Direction = Literal["bullish", "bearish", "mixed", "neutral"]


# ── TF metadata ────────────────────────────────────────────────────
TF_MINUTES: dict[str, int] = {
    "1m": 1, "5m": 5, "15m": 15, "30m": 30,
    "1h": 60, "4h": 240, "D": 1440,
}

DEFAULT_TFS: tuple[str, ...] = ("1m", "5m", "15m", "1h", "4h", "D")


# ── TF weights (spec section 1: 100% weighted model) ───────────────
# Sum must equal 1.0. Higher TF = louder vote.
DEFAULT_TF_WEIGHTS: dict[str, float] = {
    "D":   0.30,
    "4h":  0.25,
    "1h":  0.20,
    "15m": 0.12,
    "5m":  0.08,
    "1m":  0.05,
}

# Minimum gap for a cross to count (5 bps of MA value) — used by
# ma_cross_events() for event logging only, NOT by the vote.
DEFAULT_MIN_CROSS_GAP = 0.0005

# Confidence thresholds (legacy helper — used by is_strong/is_weak)
CONF_STRONG = 0.70
CONF_WEAK   = 0.40

# ── scoring thresholds (spec section 4) ────────────────────────────
BAND_STRONG = 0.70        # |S| ≥ 0.70 → strong alignment
BAND_BIAS   = 0.30        # 0.30 ≤ |S| < 0.70 → bias
MIXED_MAX   = 0.10        # |S| < 0.10 → neutral, else mixed


# ── NEW: dead zone & confidence shaping ────────────────────────────
# Per-TF vote is 0 when |fast − slow| / ATR < NEUTRAL_GAP_ATR.
# 0.10 ATR ≈ "within normal noise on this timeframe".
NEUTRAL_GAP_ATR = 0.10

# |gap|/ATR at which strength saturates to 1.0 (a "fully decisive" gap).
STRENGTH_FULL_ATR = 0.50

# Freshness decays linearly from 1.0 at age=0 to FRESH_FLOOR at
# FRESH_HORIZON_MIN minutes, then stays at FRESH_FLOOR.
FRESH_HORIZON_MIN = 720.0   # 12 hours on reference TF
FRESH_FLOOR       = 0.40

# ATR period for the per-TF gap normalization
ATR_PERIOD = 14


# ── configs ────────────────────────────────────────────────────────
@dataclass(frozen=True, slots=True)
class MAConfig:
    period:  int      = 50
    ma_type: MAType   = "ema"
    price:   PriceSrc = "close"
    shift:   int      = 0


@dataclass(frozen=True, slots=True)
class MATrendConfig:
    fast: MAConfig = MAConfig(period=20,  ma_type="ema")
    slow: MAConfig = MAConfig(period=200, ma_type="ema")
    slope_lookback: int = 3


# ── output shapes ──────────────────────────────────────────────────
@dataclass(frozen=True, slots=True)
class MATrend:
    """Single-TF snapshot. Returned by trend()."""
    bias:     int
    cross:    int
    slope:    float
    distance: float
    aligned:  bool
    fast_ma:  float
    slow_ma:  float
    reason:   str
    # ── NEW fields (defaulted so existing callers keep working) ──
    direction: int   = 0       # the VOTE that feeds S (+1/−1/0)
    gap_atr:   float = 0.0     # (fast − slow) / ATR
    atr:       float = 0.0     # ATR value used for the gap


@dataclass(frozen=True, slots=True)
class TFState:
    """
    Per-TF event — Level A output.

    `direction` is the vote that feeds the weighted score:
        +1  fast above slow by ≥ NEUTRAL_GAP_ATR · ATR
        −1  fast below slow by ≥ NEUTRAL_GAP_ATR · ATR
         0  dead zone / equal / insufficient bars

    `cross` is the raw crossover sign (fast > slow → +1) for logging
    and for ma_cross_events(). It is NOT what feeds S anymore.

    `gap_atr` is the gap size that determined the vote, exposed so
    the aggregate confidence can be computed from real strength.
    """
    tf:        str
    direction: int              # the VOTE (+1 / -1 / 0)   ← feeds S
    bias:      int
    cross:     int              # raw sign of (fast − slow)  ← logging
    slope:     float
    distance:  float
    aligned:   bool
    fast_ma:   float
    slow_ma:   float
    minutes_span: float
    reason:    str
    # ── NEW fields ──
    gap_atr:   float = 0.0      # |fast − slow| / ATR  (signed)
    atr:       float = 0.0

    @property
    def is_bull(self) -> bool:
        return self.direction > 0

    @property
    def is_bear(self) -> bool:
        return self.direction < 0

    @property
    def is_neutral(self) -> bool:
        return self.direction == 0

    def to_dict(self) -> dict:
        return {
            "tf": self.tf, "direction": self.direction,
            "bias": self.bias, "cross": self.cross,
            "slope": round(self.slope, 6),
            "distance": round(self.distance, 6),
            "aligned": self.aligned,
            "fast_ma": round(self.fast_ma, 5),
            "slow_ma": round(self.slow_ma, 5),
            "minutes_span": self.minutes_span,
            "gap_atr": round(self.gap_atr, 4),
            "atr": round(self.atr, 5),
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class CrossEvent:
    index:     int
    unix:      int
    ny_time:   str
    direction: int
    fast:      float
    slow:      float
    gap:       float
    close:     float
    tf:        str = ""


@dataclass(frozen=True, slots=True)
class MATrendSnapshot:
    """
    Complete multi-TF snapshot — the ONE thing analysis.py consumes.

    Level A: `per_tf`   — {tf: TFState} with signed vote
    Level B: `weighted_score` — signed S ∈ [−1, +1]
             `direction`      — banded classification of S
             `confidence`     — agreement × strength × freshness
             `band`           — spec label
    """
    symbol:     str
    as_of_unix: int
    direction:  Direction
    confidence: float          # real confidence, NOT |S|
    bull_score: float          # share of TOTAL weight on bull TFs
    bear_score: float          # share of TOTAL weight on bear TFs
    weighted_score: float      # raw signed S ∈ [−1, +1]

    # ── NEW: the three factors behind `confidence` ──
    agreement: float = 0.0     # = |S|
    strength:  float = 0.0     # mean(|gap_atr|) over voting TFs, normalized
    freshness: float = 1.0     # 1.0 fresh → FRESH_FLOOR stale

    per_tf:     dict[str, TFState] = field(default_factory=dict)

    # last cross across all TFs
    last_cross_direction: int = 0
    last_cross_unix:      int = 0
    last_cross_tf:        str = ""
    minutes_since_cross:  float = -1.0

    # how long current direction has held (measured on reference TF)
    minutes_in_direction: float = 0.0

    reason: str = ""

    # ── convenience ─────────────────────────────────────────────
    def aligned_with(self, side: str) -> bool:
        if side == "BUY":  return self.direction == "bullish"
        if side == "SELL": return self.direction == "bearish"
        return False

    def per_tf_direction(self, tf: str) -> int:
        s = self.per_tf.get(tf)
        return s.direction if s else 0

    @property
    def band(self) -> str:
        """Spec section 4 label for the current weighted score."""
        s = self.weighted_score
        if s >=  BAND_STRONG: return "strong-bull"
        if s >=  BAND_BIAS:   return "bull-bias"
        if s <= -BAND_STRONG: return "strong-bear"
        if s <= -BAND_BIAS:   return "bear-bias"
        return "mixed"

    @property
    def higher_tf_direction(self) -> int:
        for tf in ("D", "4h", "1h", "30m", "15m", "5m", "1m"):
            s = self.per_tf.get(tf)
            if s is not None:
                return s.direction
        return 0

    @property
    def lower_tf_direction(self) -> int:
        for tf in ("1m", "5m", "15m", "30m", "1h", "4h", "D"):
            s = self.per_tf.get(tf)
            if s is not None:
                return s.direction
        return 0

    @property
    def is_strong(self) -> bool:
        return self.direction != "mixed" and abs(self.weighted_score) >= BAND_STRONG

    @property
    def is_weak(self) -> bool:
        return abs(self.weighted_score) < BAND_BIAS

    @property
    def neutral_count(self) -> int:
        return sum(1 for s in self.per_tf.values() if s.direction == 0)

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "as_of": self.as_of_unix,
            "direction": self.direction,
            "confidence": round(self.confidence, 3),
            "agreement": round(self.agreement, 3),
            "strength":  round(self.strength, 3),
            "freshness": round(self.freshness, 3),
            "weighted_score": round(self.weighted_score, 3),
            "band": self.band,
            "bull_score": round(self.bull_score, 3),
            "bear_score": round(self.bear_score, 3),
            "last_cross": {
                "direction": self.last_cross_direction,
                "unix": self.last_cross_unix,
                "tf": self.last_cross_tf,
                "minutes_ago": round(self.minutes_since_cross, 1),
            },
            "minutes_in_direction": round(self.minutes_in_direction, 1),
            "reason": self.reason,
            "per_tf": {tf: s.to_dict() for tf, s in self.per_tf.items()},
        }


# ── default per-TF configs ─────────────────────────────────────────
DEFAULT_PER_TF_CONFIG: dict[str, MATrendConfig] = {
    "1m":  MATrendConfig(fast=MAConfig(20, "ema"), slow=MAConfig(200, "ema")),
    "5m":  MATrendConfig(fast=MAConfig(20, "ema"), slow=MAConfig(200, "ema")),
    "15m": MATrendConfig(fast=MAConfig(20, "ema"), slow=MAConfig(200, "ema")),
    "1h":  MATrendConfig(fast=MAConfig(20, "ema"), slow=MAConfig(200, "ema")),
    "4h":  MATrendConfig(fast=MAConfig(20, "ema"), slow=MAConfig(100, "ema")),
    "D":   MATrendConfig(fast=MAConfig(10, "ema"), slow=MAConfig(50,  "ema")),
}

REFERENCE_TF = "15m"
REFERENCE_LOOKBACK_BARS = 200


# ── price sources ──────────────────────────────────────────────────
def _price_series(candles: Sequence, src: PriceSrc) -> np.ndarray:
    o = np.fromiter((c.open  for c in candles), dtype=float, count=len(candles))
    h = np.fromiter((c.high  for c in candles), dtype=float, count=len(candles))
    l = np.fromiter((c.low   for c in candles), dtype=float, count=len(candles))
    c_ = np.fromiter((c.close for c in candles), dtype=float, count=len(candles))

    if src == "open":   return o
    if src == "close":  return c_
    if src == "hl2":    return (h + l) / 2.0
    if src == "hlc3":   return (h + l + c_) / 3.0
    if src == "ohlc4":  return (o + h + l + c_) / 4.0
    if src == "wclose": return (h + l + 2.0 * c_) / 4.0
    raise ValueError(f"unknown price source: {src!r}")


# ── ATR (needed for the gap normalization) ─────────────────────────
def _atr(candles: Sequence, n: int = ATR_PERIOD) -> float:
    """
    Wilder's ATR at the last bar. Returns 0.0 if not enough bars.

    Uses true range: max(H−L, |H−prevC|, |L−prevC|).
    """
    if len(candles) < n + 1:
        return 0.0
    trs = np.empty(len(candles) - 1, dtype=float)
    prev_close = float(candles[0].close)
    for i in range(1, len(candles)):
        h = float(candles[i].high)
        l = float(candles[i].low)
        c_prev = prev_close
        trs[i - 1] = max(h - l, abs(h - c_prev), abs(l - c_prev))
        prev_close = float(candles[i].close)
    # Wilder smoothing, seeded with the simple mean of the first n TRs
    if len(trs) < n:
        return 0.0
    atr = float(trs[:n].mean())
    for tr in trs[n:]:
        atr = (atr * (n - 1) + float(tr)) / n
    return atr


# ── MA kernels ─────────────────────────────────────────────────────
def _sma(x, n):
    out = np.full_like(x, np.nan, dtype=float)
    if n <= 0 or len(x) < n: return out
    cs = np.cumsum(np.insert(x, 0, 0.0))
    out[n - 1:] = (cs[n:] - cs[:-n]) / n
    return out


def _ema(x, n):
    out = np.full_like(x, np.nan, dtype=float)
    if n <= 0 or len(x) < n: return out
    a = 2.0 / (n + 1.0)
    out[n - 1] = x[:n].mean()
    for i in range(n, len(x)):
        out[i] = a * x[i] + (1.0 - a) * out[i - 1]
    return out


def _wma(x, n):
    out = np.full_like(x, np.nan, dtype=float)
    if n <= 0 or len(x) < n: return out
    w = np.arange(1, n + 1, dtype=float)
    wsum = w.sum()
    for i in range(n - 1, len(x)):
        out[i] = float(np.dot(x[i - n + 1:i + 1], w) / wsum)
    return out


def _hma(x, n):
    half = max(1, int(n / 2))
    sq   = max(1, int(np.sqrt(n)))
    return _wma(2.0 * _wma(x, half) - _wma(x, n), sq)


def _kama(x, n, fast=2, slow=30):
    out = np.full_like(x, np.nan, dtype=float)
    if n <= 1 or len(x) <= n: return out
    out[n] = x[: n + 1].mean()
    a_fast, a_slow = 2.0 / (fast + 1.0), 2.0 / (slow + 1.0)
    for i in range(n + 1, len(x)):
        change     = abs(x[i] - x[i - n])
        volatility = float(np.abs(np.diff(x[i - n:i + 1])).sum())
        er = 0.0 if volatility == 0 else change / volatility
        sc = (er * (a_fast - a_slow) + a_slow) ** 2
        out[i] = out[i - 1] + sc * (x[i] - out[i - 1])
    return out


_KERNELS = {
    "sma": _sma, "ema": _ema, "wma": _wma, "hma": _hma,
    "kama": _kama, "adaptive": _kama,
}


def _ma(x, cfg: MAConfig) -> np.ndarray:
    k = _KERNELS.get(cfg.ma_type)
    if k is None:
        raise ValueError(f"unknown ma_type: {cfg.ma_type!r}")
    return k(x, cfg.period)


# ── public primitives (single-TF) ──────────────────────────────────
def ma(candles: Sequence, cfg: MAConfig) -> np.ndarray:
    if not candles:
        return np.array([], dtype=float)
    px = _price_series(candles, cfg.price)
    series = _ma(px, cfg)
    if cfg.shift > 0:
        series = np.concatenate([np.full(cfg.shift, np.nan), series[:-cfg.shift]])
    return series


def trend(candles: Sequence,
          cfg: MATrendConfig = MATrendConfig()) -> Optional[MATrend]:
    need = (max(cfg.fast.period, cfg.slow.period)
            + cfg.fast.shift + cfg.slow.shift + cfg.slope_lookback + 1)
    if len(candles) < need:
        return None

    fast = ma(candles, cfg.fast)
    slow = ma(candles, cfg.slow)
    last_close = float(candles[-1].close)
    f_last, s_last = fast[-1], slow[-1]

    if not np.isfinite(f_last) or not np.isfinite(s_last):
        return None

    # ── raw crossover (kept for backward compat + event logging) ──
    cross = 1 if f_last > s_last else -1 if f_last < s_last else 0
    bias  = 1 if last_close > s_last else -1 if last_close < s_last else 0

    lb = cfg.slope_lookback
    f_prev = fast[-1 - lb]
    slope = (0.0 if not np.isfinite(f_prev) or f_prev == 0
             else float((f_last - f_prev) / f_prev))
    distance = float((last_close - f_last) / f_last) if f_last else 0.0
    aligned = (cross > 0 and slope > 0) or (cross < 0 and slope < 0)

    # ── NEW: ATR-normalized gap → the VOTE ───────────────────────
    atr_val = _atr(candles, ATR_PERIOD)
    if atr_val > 0.0:
        gap_atr = float((f_last - s_last) / atr_val)
    else:
        gap_atr = 0.0

    if atr_val <= 0.0:
        # not enough data for ATR — fall back to raw cross, no dead zone
        direction = cross
    elif gap_atr >  NEUTRAL_GAP_ATR:
        direction =  1
    elif gap_atr < -NEUTRAL_GAP_ATR:
        direction = -1
    else:
        direction =  0        # dead zone — this is the fix

    if direction > 0 and slope > 0:
        why = "bull"
    elif direction < 0 and slope < 0:
        why = "bear"
    elif direction == 0:
        why = f"neutral gap={gap_atr:+.3f}ATR"
    else:
        why = (f"mixed dir={direction:+d} slope={slope:+.4f} "
               f"gap={gap_atr:+.3f}ATR")

    return MATrend(
        bias=bias, cross=cross, slope=slope, distance=distance,
        aligned=aligned, fast_ma=float(f_last), slow_ma=float(s_last),
        reason=why,
        direction=direction, gap_atr=gap_atr, atr=atr_val,
    )


def ma_cross_events(candles: Sequence,
                    cfg: MATrendConfig = MATrendConfig(),
                    *, min_gap: float = 0.0) -> list[CrossEvent]:
    if not candles:
        return []
    fast = ma(candles, cfg.fast)
    slow = ma(candles, cfg.slow)
    n = min(len(fast), len(slow))
    if n < 2:
        return []

    events: list[CrossEvent] = []
    prev_sign: Optional[int] = None
    for i in range(n):
        f, s = fast[i], slow[i]
        if not (np.isfinite(f) and np.isfinite(s)):
            continue
        sign = 1 if f > s else -1 if f < s else 0
        if sign == 0:
            continue
        if prev_sign is not None and sign != prev_sign:
            gap = (f - s) / s if s else 0.0
            if abs(gap) >= min_gap:
                c = candles[i]
                ny = getattr(c, "ny_time", None)
                events.append(CrossEvent(
                    index=i,
                    unix=int(getattr(c, "unix_time", -1)),
                    ny_time=ny.isoformat() if hasattr(ny, "isoformat") else "",
                    direction=sign,
                    fast=float(f), slow=float(s), gap=float(gap),
                    close=float(c.close),
                ))
        prev_sign = sign
    return events


def allows(t: Optional[MATrend], side: str, *,
           require_aligned: bool = True) -> bool:
    if t is None: return False
    if require_aligned and not t.aligned: return False
    if side == "BUY":  return t.bias >= 0 and t.direction >= 0
    if side == "SELL": return t.bias <= 0 and t.direction <= 0
    return False


# ── internal helpers for measure() ────────────────────────────────
def _tf_state(tf: str, t: MATrend, cfg: MATrendConfig) -> TFState:
    """
    Convert a single-TF MATrend into a TFState event.

    `direction` (the VOTE) is the ATR-gated value from trend().
    `cross` is preserved for logging / event consumers.
    """
    return TFState(
        tf=tf,
        direction=t.direction,                # +1 / −1 / 0  ← feeds S
        bias=t.bias, cross=t.cross, slope=t.slope, distance=t.distance,
        aligned=t.aligned,
        fast_ma=t.fast_ma, slow_ma=t.slow_ma,
        minutes_span=cfg.slow.period * TF_MINUTES.get(tf, 60),
        reason=t.reason,
        gap_atr=t.gap_atr, atr=t.atr,
    )


def _aggregate_direction(
    per_tf: dict[str, TFState],
    weights: dict[str, float],
) -> tuple[Direction, float, float, float, float, float]:
    """
    Level B — spec section 4.

        S = Σ Wᵢ · Dᵢ,   Dᵢ ∈ {−1, 0, +1}

    Returns:
        direction   : "bullish" | "bearish" | "mixed" | "neutral"
        agreement   : |S|                (vote unanimity)
        bull_share  : ΣWᵢ for bull votes / total available weight
        bear_share  : ΣWᵢ for bear votes / total available weight
        weighted    : signed S ∈ [−1, +1]
        strength    : mean(|gap_atr|) over *voting* TFs, clipped to [0,1]
                      after dividing by STRENGTH_FULL_ATR
    """
    total_w = sum(weights.get(tf, 0.0) for tf in per_tf)
    if total_w <= 0.0:
        return "neutral", 0.0, 0.0, 0.0, 0.0, 0.0

    bull_w = 0.0
    bear_w = 0.0
    gap_sum = 0.0
    gap_count = 0

    for tf, s in per_tf.items():
        w = weights.get(tf, 0.0)
        if w <= 0.0:
            continue
        if s.direction > 0:
            bull_w += w
        elif s.direction < 0:
            bear_w += w
        if s.direction != 0:
            gap_sum += abs(s.gap_atr)
            gap_count += 1

    S = (bull_w - bear_w) / total_w

    if S >= BAND_STRONG:        direction = "bullish"
    elif S >= BAND_BIAS:        direction = "bullish"
    elif S <= -BAND_STRONG:     direction = "bearish"
    elif S <= -BAND_BIAS:       direction = "bearish"
    elif abs(S) < MIXED_MAX:    direction = "neutral"
    else:                       direction = "mixed"

    bull_share = bull_w / total_w
    bear_share = bear_w / total_w

    if gap_count == 0:
        strength = 0.0
    else:
        mean_gap = gap_sum / gap_count
        strength = min(1.0, mean_gap / STRENGTH_FULL_ATR)

    return direction, abs(S), bull_share, bear_share, S, strength


def _freshness(minutes_in_direction: float) -> float:
    """
    1.0 for a fresh flip, decaying linearly to FRESH_FLOOR by
    FRESH_HORIZON_MIN minutes, then flat.
    """
    if minutes_in_direction <= 0.0:
        return 1.0
    if minutes_in_direction >= FRESH_HORIZON_MIN:
        return FRESH_FLOOR
    frac = minutes_in_direction / FRESH_HORIZON_MIN
    return 1.0 - (1.0 - FRESH_FLOOR) * frac


def _find_last_cross(
    windows: dict[tuple[str, str], "Window"],
    symbol: str,
    tfs: tuple[str, ...],
    cfg_map: dict[str, MATrendConfig],
    min_gap: float,
) -> tuple[int, int, str]:
    """Return (unix, direction, tf) of the most recent cross."""
    best_unix = 0
    best_dir = 0
    best_tf = ""

    for tf in tfs:
        w = windows.get((symbol, tf))
        if w is None: continue
        cfg = cfg_map.get(tf)
        if cfg is None: continue
        events = ma_cross_events(w.bars(), cfg, min_gap=min_gap)
        if not events: continue
        latest = events[-1]
        if latest.unix > best_unix:
            best_unix = latest.unix
            best_dir = latest.direction
            best_tf = tf
    return best_unix, best_dir, best_tf


def _minutes_in_direction(
    windows: dict[tuple[str, str], "Window"],
    symbol: str,
    current_direction: str,
    cfg_map: dict[str, MATrendConfig],
) -> float:
    """
    Minutes since the reference TF's *vote* last differed from the
    sign implied by `current_direction`.

    Uses the numeric vote (t.direction) directly — no `aligned` gate,
    no string comparison — so a dead-zone reading (dir=0) does NOT
    reset the clock. Only a true sign flip (+1 ↔ −1) counts as a
    change, which is what "the trend changed" should mean.
    """
    if current_direction in ("neutral", "mixed"):
        return 0.0

    want_sign = 1 if current_direction == "bullish" else -1

    ref_cfg = cfg_map.get(REFERENCE_TF)
    ref_w = windows.get((symbol, REFERENCE_TF))
    if ref_cfg is None or ref_w is None:
        return 0.0

    bars = ref_w.bars()
    if len(bars) < ref_cfg.slow.period + 5:
        return 0.0

    lookback = min(REFERENCE_LOOKBACK_BARS, len(bars))
    start = len(bars) - lookback

    flip_idx: Optional[int] = None
    for i in range(len(bars) - 2, start - 1, -1):
        t = trend(bars[: i + 1], ref_cfg)
        if t is None:
            continue
        # Only a real sign flip counts. dir=0 (dead zone) keeps the
        # clock running — the trend didn't change, the market just
        # went quiet on this TF.
        if t.direction != 0 and t.direction != want_sign:
            flip_idx = i + 1
            break

    if flip_idx is None:
        oldest = bars[start]
        newest = bars[-1]
    else:
        oldest = bars[flip_idx]
        newest = bars[-1]

    return float((newest.unix_time - oldest.unix_time) / 60.0)


# ── THE API — one call from analysis.py ───────────────────────────
def measure(
    windows: dict[tuple[str, str], "Window"],
    symbol: str,
    *,
    tfs: Optional[Sequence[str]] = None,
    per_tf_config: Optional[dict[str, MATrendConfig]] = None,
    tf_weights: Optional[dict[str, float]] = None,
    min_cross_gap: float = DEFAULT_MIN_CROSS_GAP,
) -> Optional[MATrendSnapshot]:
    """
    Compute full multi-TF MA snapshot for `symbol`.
    Returns None only if no TF has enough bars.
    """
    tfs_tuple = tuple(tfs or DEFAULT_TFS)
    cfg_map = per_tf_config or DEFAULT_PER_TF_CONFIG
    weights = tf_weights or DEFAULT_TF_WEIGHTS

    # ── 1. per-TF states (Level A) ─────────────────────────────
    per_tf: dict[str, TFState] = {}
    as_of = 0
    for tf in tfs_tuple:
        w = windows.get((symbol, tf))
        if w is None:
            continue
        bars = w.bars()
        if not bars:
            continue
        cfg = cfg_map.get(tf)
        if cfg is None:
            continue
        t = trend(bars, cfg)
        if t is None:
            continue
        per_tf[tf] = _tf_state(tf, t, cfg)
        if int(getattr(bars[-1], "unix_time", 0)) > as_of:
            as_of = int(getattr(bars[-1], "unix_time", 0))

    if not per_tf:
        return None

    # ── 2. aggregate (Level B) ─────────────────────────────────
    direction, agreement, bull, bear, S, strength = _aggregate_direction(
        per_tf, weights,
    )

    # ── 3. duration (needed before freshness) ──────────────────
    duration = _minutes_in_direction(windows, symbol, direction, cfg_map)

    # ── 4. real confidence = agreement × strength × freshness ──
    fresh = _freshness(duration)
    confidence = agreement * strength * fresh

    # ── 5. last cross ──────────────────────────────────────────
    last_x_unix, last_x_dir, last_x_tf = _find_last_cross(
        windows, symbol, tfs_tuple, cfg_map, min_cross_gap,
    )
    minutes_since_cross = (
        (as_of - last_x_unix) / 60.0 if last_x_unix > 0 else -1.0
    )

    # ── 6. reason ──────────────────────────────────────────────
    parts = [
        f"S={S:+.2f} {direction} conf={confidence:.2f}",
        f"(agree={agreement:.2f} str={strength:.2f} fresh={fresh:.2f})",
    ]
    neutral_n = sum(1 for s in per_tf.values() if s.direction == 0)
    if neutral_n > 0:
        parts.append(f"neutral_tfs={neutral_n}")
    if duration > 0:
        parts.append(f"held {duration:.0f}min")
    bull_tfs = sorted(tf for tf, s in per_tf.items() if s.direction > 0)
    bear_tfs = sorted(tf for tf, s in per_tf.items() if s.direction < 0)
    if direction == "bullish" and bull_tfs:
        parts.append(f"bull on {','.join(bull_tfs)}")
    elif direction == "bearish" and bear_tfs:
        parts.append(f"bear on {','.join(bear_tfs)}")
    if last_x_dir != 0:
        parts.append(f"last cross {last_x_tf} {'+' if last_x_dir > 0 else '-'}")

    return MATrendSnapshot(
        symbol=symbol,
        as_of_unix=as_of,
        direction=direction,
        confidence=confidence,
        bull_score=bull,
        bear_score=bear,
        weighted_score=S,
        agreement=agreement,
        strength=strength,
        freshness=fresh,
        per_tf=per_tf,
        last_cross_direction=last_x_dir,
        last_cross_unix=last_x_unix,
        last_cross_tf=last_x_tf,
        minutes_since_cross=minutes_since_cross,
        minutes_in_direction=duration,
        reason=" | ".join(parts),
    )


def measure_all(
    windows: dict[tuple[str, str], "Window"],
    *,
    symbols: Optional[Sequence[str]] = None,
    **kwargs,
) -> dict[str, MATrendSnapshot]:
    """measure() for every symbol in `windows` (or a given list)."""
    if symbols is None:
        seen: set[str] = set()
        for (sym, _tf) in windows.keys():
            seen.add(sym)
        symbols = sorted(seen)

    out: dict[str, MATrendSnapshot] = {}
    for sym in symbols:
        snap = measure(windows, sym, **kwargs)
        if snap is not None:
            out[sym] = snap
    return out


__all__ = [
    # THE API
    "measure", "measure_all", "MATrendSnapshot",
    # single-TF primitives
    "ma", "trend", "allows", "ma_cross_events",
    "MATrend", "TFState", "CrossEvent",
    # configs & types
    "MAConfig", "MATrendConfig",
    "Direction", "PriceSrc", "MAType",
    "DEFAULT_TFS", "DEFAULT_TF_WEIGHTS", "DEFAULT_PER_TF_CONFIG",
    "TF_MINUTES", "CONF_STRONG", "CONF_WEAK",
    "REFERENCE_TF", "REFERENCE_LOOKBACK_BARS",
    # scoring
    "BAND_STRONG", "BAND_BIAS", "MIXED_MAX",
    # new tuning knobs
    "NEUTRAL_GAP_ATR", "STRENGTH_FULL_ATR",
    "FRESH_HORIZON_MIN", "FRESH_FLOOR", "ATR_PERIOD",
]