# src/logic/liquidity.py
"""
Liquidity — positioned, decay-weighted map of resting liquidity.

GOAL
────
Answer, at any `now`:
    "Where are we, and what are the short-, medium-, long-term price
     objectives above and below us?"

Sources (all as-of `now`, never future bars):
    A. Fractal swings          — 15m / 1h / 4h / D  (valid extremes only)
    B. Sessions                — London, NY AM, NY PM (high) ;
                                 Asian, NY Lunch      (low)
    C. Prior day               — PDH, PDL, weekly open, daily open
    D. Round-number ladder     — projected ±6000 from price, 1000 / 1200 / 1500 / …
    E. Equal highs / equal lows— highest-conviction sweep magnets

Weighting
─────────
    strength = TF weight × source weight × touch weight × decay weight
    decay    = 20 trading days (CURRENT ≤5, INTERMEDIATE 5–15,
               AGING 15–20, EXPIRED >20 → dropped)

Lifecycle
─────────
    OPEN   → TESTED (wick through)  → TAKEN (close beyond + MSS structure break)

Replay safety
─────────────
Pure function of (windows, symbol, now). Zero internal state. Every
DataFrame slice is `ny_time <= now`. Identical in live and replay.

Public API
──────────
    from src.logic.liquidity import liquidity_measure, LiquiditySnapshot
    snap = liquidity_measure(windows, symbol, now)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Optional, Sequence

import pandas as pd

from src.logic.fractals import analyze as fractal_analyze, FractalNode, FractalResult
from src.logic.mss import measure as mss_measure
from src.logic.profile import (
    SessionProfile, SessionName, MarketState, SESSION_WINDOWS,
)
from src.pipeline.time import NY, SessionCalendar


# ═══════════════════════════════════════════════════════════════════
# CONSTANTS — weights & decay
# ═══════════════════════════════════════════════════════════════════

SWING_TFS: tuple[str, ...] = ("15m", "1h", "4h", "D")

TF_WEIGHT: dict[str, float] = {
    "D":   1.00,
    "4h":  0.85,
    "1h":  0.60,
    "15m": 0.40,
}

SESSION_WEIGHT: dict[SessionName, float] = {
    SessionName.LONDON:   0.75,
    SessionName.NY_AM:    0.75,
    SessionName.NY_PM:    0.75,
    SessionName.ASIAN:    0.30,
    SessionName.NY_LUNCH: 0.25,
    SessionName.REBALANCE: 0.0,   # not a liquidity session
}

PRIOR_DAY_WEIGHT = {
    "PDH":        0.80,
    "PDL":        0.80,
    "WEEKLY_OPEN": 0.70,
    "DAILY_OPEN":  0.50,
}

ROUND_WEIGHT = {"1000": 0.50, "500": 0.40, "200": 0.30}
ROUND_LADDER_CAP = 6000.0        # ± from current price
ROUND_BIG_FIGURE = 1000.0
ROUND_OFFSETS     = (0.0, 200.0, 500.0, 800.0)

EQUAL_EXTREME_WEIGHT = 0.90
EQUAL_TOLERANCE_PIPS = 5.0       # two swings within 5 pips = equal

# decay thresholds, in TRADING DAYS
DECAY_CURRENT_MAX     = 5
DECAY_INTERMEDIATE_MAX = 15
DECAY_AGING_MAX       = 20

# how many pools per horizon tier
MEDIUM_TERM_COUNT = 3
LONG_TERM_COUNT   = 3

# defaults
DEFAULT_PIP_SIZE = 1.0           # Gold: 1 pip = 1 full point


# ═══════════════════════════════════════════════════════════════════
# TYPES
# ═══════════════════════════════════════════════════════════════════

@dataclass(frozen=True, slots=True)
class LiquidityPool:
    price: float
    side: str                 # "BUY_SIDE" (above) | "SELL_SIDE" (below)
    source: str               # "SWING_4H" | "SESSION_LONDON" | "PDH" | "ROUND_1500" | ...
    timeframe: Optional[str]  # "15m"|"1h"|"4h"|"D"|None
    created_at: datetime
    age_trading_days: int
    decay_label: str          # "CURRENT" | "INTERMEDIATE" | "AGING"
    strength: float           # 0.0..1.0
    state: str                # "OPEN" | "TESTED" | "TAKEN"
    taken_at: Optional[datetime]
    distance_pips: float      # signed (positive above price, negative below)
    touches: int

    def to_dict(self) -> dict:
        return {
            "price": round(self.price, 2),
            "side": self.side,
            "source": self.source,
            "timeframe": self.timeframe,
            "created_at": self.created_at.isoformat(),
            "age_trading_days": self.age_trading_days,
            "decay_label": self.decay_label,
            "strength": round(self.strength, 3),
            "state": self.state,
            "taken_at": self.taken_at.isoformat() if self.taken_at else None,
            "distance_pips": round(self.distance_pips, 1),
            "touches": self.touches,
        }


@dataclass(frozen=True, slots=True)
class LiquiditySnapshot:
    # ── current context ──────────────────────────────────────
    now: datetime
    price: float
    trading_day: date
    session: Optional[str]
    today_high: float
    today_low: float
    range_position: float          # 0.0 at low, 1.0 at high

    # ── horizon-bucketed targets (the forward prediction) ────
    short_term_above: Optional[LiquidityPool]
    short_term_below: Optional[LiquidityPool]
    medium_term_above: list[LiquidityPool]
    medium_term_below: list[LiquidityPool]
    long_term_above: list[LiquidityPool]
    long_term_below: list[LiquidityPool]

    # ── equal-H/L (highest-conviction magnets) ───────────────
    equal_highs_near: Optional[LiquidityPool]
    equal_lows_near: Optional[LiquidityPool]

    # ── full lists ───────────────────────────────────────────
    pools: list[LiquidityPool]
    taken_today: list[LiquidityPool]

    def open_above(self, price: Optional[float] = None) -> list[LiquidityPool]:
        p = price if price is not None else self.price
        return sorted(
            (x for x in self.pools if x.state == "OPEN" and x.price > p),
            key=lambda x: x.price,
        )

    def open_below(self, price: Optional[float] = None) -> list[LiquidityPool]:
        p = price if price is not None else self.price
        return sorted(
            (x for x in self.pools if x.state == "OPEN" and x.price < p),
            key=lambda x: x.price, reverse=True,
        )

    def strongest(self) -> Optional[LiquidityPool]:
        open_pools = [x for x in self.pools if x.state == "OPEN"]
        return max(open_pools, key=lambda x: x.strength) if open_pools else None


# ═══════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════

def _as_ny(now: datetime) -> datetime:
    return now.astimezone(NY) if now.tzinfo is not None else now.replace(tzinfo=NY)


def _count_trading_days(start: datetime, end: datetime) -> int:
    """Number of 18:00→17:00 rolls between two NY datetimes."""
    if start >= end:
        return 0
    start_day = SessionCalendar.trading_day_date(start)
    end_day   = SessionCalendar.trading_day_date(end)
    return max(0, (end_day - start_day).days)


def _decay(age_trading_days: int) -> tuple[float, str]:
    """(weight, label) for a level of given trading-day age."""
    if age_trading_days <= DECAY_CURRENT_MAX:
        return 1.0, "CURRENT"
    if age_trading_days <= DECAY_INTERMEDIATE_MAX:
        # linear 1.0 → 0.5
        span = DECAY_INTERMEDIATE_MAX - DECAY_CURRENT_MAX
        frac = (age_trading_days - DECAY_CURRENT_MAX) / span
        return 1.0 - 0.5 * frac, "INTERMEDIATE"
    if age_trading_days <= DECAY_AGING_MAX:
        # linear 0.5 → 0.2
        span = DECAY_AGING_MAX - DECAY_INTERMEDIATE_MAX
        frac = (age_trading_days - DECAY_INTERMEDIATE_MAX) / span
        return 0.5 - 0.3 * frac, "AGING"
    return 0.0, "EXPIRED"


def _bars_to_df(bars: Sequence) -> pd.DataFrame:
    """Convert a list of Candle objects to a DataFrame (only the fields we need)."""
    if not bars:
        return pd.DataFrame(columns=["ny_time", "open", "high", "low", "close"])
    return pd.DataFrame({
        "ny_time": [b.ny_time for b in bars],
        "open":    [b.open    for b in bars],
        "high":    [b.high    for b in bars],
        "low":     [b.low     for b in bars],
        "close":   [b.close   for b in bars],
    })


def _side_of(price: float, ref: float) -> str:
    return "BUY_SIDE" if price > ref else "SELL_SIDE"


# ═══════════════════════════════════════════════════════════════════
# BUILDER 1 — FRACTAL SWINGS
# ═══════════════════════════════════════════════════════════════════

def _from_swings(
    windows: dict, symbol: str, now: datetime, price: float,
) -> list[LiquidityPool]:
    out: list[LiquidityPool] = []
    for tf in SWING_TFS:
        w = windows.get((symbol, tf))
        if w is None:
            continue
        bars = w.bars()
        if len(bars) < 3:
            continue
        # as-of slice: never read future bars
        asof = [b for b in bars if b.ny_time <= now]
        if len(asof) < 3:
            continue
        result = fractal_analyze(asof, verbose=False)
        tf_w = TF_WEIGHT.get(tf, 0.40)
        for node in result.valid_extremes:
            age = _count_trading_days(node.ny_time, now)
            decay_w, decay_label = _decay(age)
            if decay_w <= 0:
                continue
            # map "swing_high" → BUY_SIDE (liquidity above); "swing_low" → SELL_SIDE
            side = "BUY_SIDE" if node.swing_type == "swing_high" else "SELL_SIDE"
            out.append(LiquidityPool(
                price=float(node.price),
                side=side,
                source=f"SWING_{tf.upper()}",
                timeframe=tf,
                created_at=node.ny_time,
                age_trading_days=age,
                decay_label=decay_label,
                strength=tf_w * decay_w * 1.0,   # touch=1.0 initially
                state="OPEN",
                taken_at=None,
                distance_pips=(node.price - price) / DEFAULT_PIP_SIZE,
                touches=1,
            ))
    return out


# ═══════════════════════════════════════════════════════════════════
# BUILDER 2 — SESSIONS
# ═══════════════════════════════════════════════════════════════════

def _from_sessions(
    windows: dict, symbol: str, now: datetime, price: float,
) -> list[LiquidityPool]:
    sp = SessionProfile()
    bounds = sp.trading_day_bounds(now)
    if bounds is None:
        return []
    day_open, day_close = bounds

    # pull 1m bars for current trading day only
    w = windows.get((symbol, "1m"))
    if w is None:
        return []
    df = _bars_to_df([b for b in w.bars() if b.ny_time <= now])
    if df.empty:
        return []
    df = df[(df["ny_time"] >= day_open) & (df["ny_time"] < day_close)]
    if df.empty:
        return []

    out: list[LiquidityPool] = []
    for name in SESSION_WEIGHT:
        if name == SessionName.REBALANCE:
            continue
        rng = sp.session_range(df, now, name)
        if rng is None or rng.bars == 0:
            continue
        src_w = SESSION_WEIGHT[name]
        if src_w <= 0:
            continue
        age = _count_trading_days(rng.start, now)
        decay_w, decay_label = _decay(age)
        if decay_w <= 0:
            continue
        for p, side in ((rng.high, "BUY_SIDE"), (rng.low, "SELL_SIDE")):
            out.append(LiquidityPool(
                price=float(p),
                side=side,
                source=f"SESSION_{name.value}",
                timeframe=None,
                created_at=rng.start,
                age_trading_days=age,
                decay_label=decay_label,
                strength=src_w * decay_w,
                state="OPEN",
                taken_at=None,
                distance_pips=(p - price) / DEFAULT_PIP_SIZE,
                touches=1,
            ))
    return out


# ═══════════════════════════════════════════════════════════════════
# BUILDER 3 — PRIOR DAY
# ═══════════════════════════════════════════════════════════════════

def _from_prior_day(
    windows: dict, symbol: str, now: datetime, price: float,
) -> list[LiquidityPool]:
    sp = SessionProfile()
    ny = _as_ny(now)
    bounds = sp.trading_day_bounds(ny)
    if bounds is None:
        return []
    day_open, _ = bounds

    w = windows.get((symbol, "1m"))
    if w is None:
        return []
    df = _bars_to_df([b for b in w.bars() if b.ny_time <= now])
    if df.empty:
        return []

    out: list[LiquidityPool] = []

    # ── PDH / PDL: previous trading day ──────────────────────
    prev_close = day_open
    prev_open  = prev_close - timedelta(hours=23)
    prev_df = df[(df["ny_time"] >= prev_open) & (df["ny_time"] < prev_close)]
    if not prev_df.empty:
        age = _count_trading_days(prev_open, now)
        decay_w, decay_label = _decay(age)
        if decay_w > 0:
            pdh = float(prev_df["high"].max())
            pdl = float(prev_df["low"].min())
            for p, side, src in (
                (pdh, "BUY_SIDE", "PDH"),
                (pdl, "SELL_SIDE", "PDL"),
            ):
                out.append(LiquidityPool(
                    price=p, side=side, source=src, timeframe="D",
                    created_at=prev_open, age_trading_days=age,
                    decay_label=decay_label,
                    strength=PRIOR_DAY_WEIGHT[src] * decay_w,
                    state="OPEN", taken_at=None,
                    distance_pips=(p - price) / DEFAULT_PIP_SIZE,
                    touches=1,
                ))

    # ── daily open: the 18:00 candle that started this day ───
    day_open_df = df[df["ny_time"] >= day_open]
    if not day_open_df.empty:
        p = float(day_open_df.iloc[0]["open"])
        out.append(LiquidityPool(
            price=p, side=_side_of(p, price), source="DAILY_OPEN",
            timeframe=None, created_at=day_open,
            age_trading_days=0, decay_label="CURRENT",
            strength=PRIOR_DAY_WEIGHT["DAILY_OPEN"],
            state="OPEN", taken_at=None,
            distance_pips=(p - price) / DEFAULT_PIP_SIZE, touches=1,
        ))

    # ── weekly open: the 18:00 Sunday that started this week ─
    week_start_dt = SessionCalendar.trading_week_start(ny)
    week_open_df = df[df["ny_time"] >= week_start_dt]
    if not week_open_df.empty:
        p = float(week_open_df.iloc[0]["open"])
        age = _count_trading_days(week_start_dt, now)
        decay_w, decay_label = _decay(age)
        if decay_w > 0:
            out.append(LiquidityPool(
                price=p, side=_side_of(p, price), source="WEEKLY_OPEN",
                timeframe=None, created_at=week_start_dt,
                age_trading_days=age, decay_label=decay_label,
                strength=PRIOR_DAY_WEIGHT["WEEKLY_OPEN"] * decay_w,
                state="OPEN", taken_at=None,
                distance_pips=(p - price) / DEFAULT_PIP_SIZE, touches=1,
            ))
    return out


# ═══════════════════════════════════════════════════════════════════
# BUILDER 4 — ROUND-NUMBER LADDER  (±6000 from price)
# ═══════════════════════════════════════════════════════════════════

def _from_round_ladder(price: float) -> list[LiquidityPool]:
    """
    Project round-number levels from price. Levels beyond ±ROUND_LADDER_CAP
    from price are dropped.
    """
    out: list[LiquidityPool] = []
    now_dt = datetime.now(tz=NY)   # informational only; created_at is a
                                   # projection stamp, not a real "formed at"
                                   # — untouched by replay because we never
                                   # compare against real bars.
    base = (price // ROUND_BIG_FIGURE) * ROUND_BIG_FIGURE

    def _emit(p: float, weight: float, src: str) -> None:
        if p <= 0:
            return
        d = p - price
        if abs(d) > ROUND_LADDER_CAP:
            return
        if abs(d) < 1e-9:            # skip price itself
            return
        out.append(LiquidityPool(
            price=float(p),
            side=_side_of(p, price),
            source=src,
            timeframe=None,
            created_at=now_dt,
            age_trading_days=0,
            decay_label="CURRENT",
            strength=weight,
            state="OPEN",
            taken_at=None,
            distance_pips=d / DEFAULT_PIP_SIZE,
            touches=1,
        ))

    # iterate ±(0..ROUND_LADDER_CAP) in 1000-blocks around base
    steps = int(ROUND_LADDER_CAP // ROUND_BIG_FIGURE) + 2
    for k in range(-steps, steps + 1):
        block = base + k * ROUND_BIG_FIGURE
        for off in ROUND_OFFSETS:
            p = block + off
            if off == 0.0:
                w, src = ROUND_WEIGHT["1000"], "ROUND_1000"
            elif off == 500.0:
                w, src = ROUND_WEIGHT["500"], "ROUND_500"
            else:
                w, src = ROUND_WEIGHT["200"], f"ROUND_{int(off)}"
            _emit(p, w, src)
    return out


# ═══════════════════════════════════════════════════════════════════
# BUILDER 5 — EQUAL HIGHS / EQUAL LOWS
# ═══════════════════════════════════════════════════════════════════

def _from_equal_extremes(
    windows: dict, symbol: str, now: datetime, price: float,
) -> list[LiquidityPool]:
    """Cluster swings across all TFs; two or more within tolerance = equal."""
    tol = EQUAL_TOLERANCE_PIPS * DEFAULT_PIP_SIZE

    highs: list[tuple[float, datetime, str]] = []
    lows:  list[tuple[float, datetime, str]] = []
    for tf in SWING_TFS:
        w = windows.get((symbol, tf))
        if w is None:
            continue
        bars = [b for b in w.bars() if b.ny_time <= now]
        if len(bars) < 3:
            continue
        res = fractal_analyze(bars, verbose=False)
        for n in res.valid_extremes:
            if n.swing_type == "swing_high":
                highs.append((n.price, n.ny_time, tf))
            else:
                lows.append((n.price, n.ny_time, tf))

    out: list[LiquidityPool] = []

    def _cluster(points, side: str, src_label: str) -> None:
        points = sorted(points, key=lambda x: x[0])
        used: set[int] = set()
        for i in range(len(points)):
            if i in used:
                continue
            cluster = [points[i]]
            for j in range(i + 1, len(points)):
                if j in used:
                    continue
                if abs(points[j][0] - points[i][0]) <= tol:
                    cluster.append(points[j])
                    used.add(j)
            if len(cluster) >= 2:
                avg_p = sum(c[0] for c in cluster) / len(cluster)
                newest = max(c[1] for c in cluster)
                age = _count_trading_days(newest, now)
                decay_w, decay_label = _decay(age)
                if decay_w <= 0:
                    continue
                out.append(LiquidityPool(
                    price=float(avg_p),
                    side=side,
                    source=src_label,
                    timeframe=None,
                    created_at=newest,
                    age_trading_days=age,
                    decay_label=decay_label,
                    strength=EQUAL_EXTREME_WEIGHT * decay_w
                             * min(1.0, len(cluster) / 3.0),
                    state="OPEN",
                    taken_at=None,
                    distance_pips=(avg_p - price) / DEFAULT_PIP_SIZE,
                    touches=len(cluster),
                ))
            used.add(i)

    _cluster(highs, "BUY_SIDE", "EQUAL_HIGHS")
    _cluster(lows,  "SELL_SIDE", "EQUAL_LOWS")
    return out


# ═══════════════════════════════════════════════════════════════════
# TAKEN CLASSIFIER — wick = TESTED, close + MSS = TAKEN
# ═══════════════════════════════════════════════════════════════════

def _mark_taken(
    pools: list[LiquidityPool],
    windows: dict, symbol: str, now: datetime,
) -> list[LiquidityPool]:
    w = windows.get((symbol, "1m"))
    if w is None:
        return pools
    bars = [b for b in w.bars() if b.ny_time <= now]
    if not bars:
        return pools

    # MSS evidence (structure breaks on 15m reference)
    mss_res = None
    w15 = windows.get((symbol, "15m"))
    if w15 is not None:
        b15 = [b for b in w15.bars() if b.ny_time <= now]
        if len(b15) >= 3:
            fr = fractal_analyze(b15, verbose=False)
            mss_res = mss_measure(b15, fr, verbose=False)

    # build MSS break-price set (for confirmation)
    break_prices: list[float] = []
    if mss_res is not None and mss_res.shifts:
        for s in mss_res.shifts:
            break_prices.append(s.broken_node.price)

    tol = EQUAL_TOLERANCE_PIPS * DEFAULT_PIP_SIZE
    out: list[LiquidityPool] = []
    for pool in pools:
        if pool.state == "TAKEN":
            out.append(pool)
            continue

        taken_at: Optional[datetime] = None
        wick_hit = False
        for b in bars:
            if b.ny_time <= pool.created_at:
                continue
            if pool.side == "BUY_SIDE":
                if b.high > pool.price:
                    wick_hit = True
                    if b.close > pool.price:
                        # close-through: check MSS confirmation
                        confirmed = any(
                            abs(pool.price - bp) <= tol for bp in break_prices
                        )
                        if confirmed:
                            taken_at = b.ny_time
                            break
            else:  # SELL_SIDE
                if b.low < pool.price:
                    wick_hit = True
                    if b.close < pool.price:
                        confirmed = any(
                            abs(pool.price - bp) <= tol for bp in break_prices
                        )
                        if confirmed:
                            taken_at = b.ny_time
                            break

        if taken_at is not None:
            out.append(LiquidityPool(
                price=pool.price, side=pool.side, source=pool.source,
                timeframe=pool.timeframe, created_at=pool.created_at,
                age_trading_days=pool.age_trading_days,
                decay_label=pool.decay_label, strength=pool.strength,
                state="TAKEN", taken_at=taken_at,
                distance_pips=pool.distance_pips, touches=pool.touches,
            ))
        elif wick_hit and pool.state == "OPEN":
            out.append(LiquidityPool(
                price=pool.price, side=pool.side, source=pool.source,
                timeframe=pool.timeframe, created_at=pool.created_at,
                age_trading_days=pool.age_trading_days,
                decay_label=pool.decay_label, strength=pool.strength,
                state="TESTED", taken_at=None,
                distance_pips=pool.distance_pips, touches=pool.touches,
            ))
        else:
            out.append(pool)
    return out


# ═══════════════════════════════════════════════════════════════════
# HORIZON BUCKETER
# ═══════════════════════════════════════════════════════════════════

def _bucket(pools: list[LiquidityPool], price: float):
    above = sorted(
        (p for p in pools if p.state == "OPEN" and p.price > price),
        key=lambda p: p.price,
    )
    below = sorted(
        (p for p in pools if p.state == "OPEN" and p.price < price),
        key=lambda p: p.price, reverse=True,
    )

    short_above = above[0] if above else None
    short_below = below[0] if below else None
    med_above = above[1:1 + MEDIUM_TERM_COUNT]
    med_below = below[1:1 + MEDIUM_TERM_COUNT]

    # long-term = strongest beyond the medium band, preferring HTF
    def _far(candidates, side_sign):
        if not candidates:
            return []
        top = sorted(candidates, key=lambda p: (-p.strength,))
        return top[:LONG_TERM_COUNT]

    far_above = _far(above[1 + MEDIUM_TERM_COUNT:], +1)
    far_below = _far(below[1 + MEDIUM_TERM_COUNT:], -1)
    return short_above, short_below, med_above, med_below, far_above, far_below


# ═══════════════════════════════════════════════════════════════════
# THE API
# ═══════════════════════════════════════════════════════════════════

def liquidity_measure(
    windows: dict,
    symbol: str,
    now: datetime,
    *,
    pip_size: float = DEFAULT_PIP_SIZE,
) -> LiquiditySnapshot:
    """
    The ONE entry point. Pure function of (windows, symbol, now).
    Reads only bars with `ny_time <= now`.
    """
    global DEFAULT_PIP_SIZE
    DEFAULT_PIP_SIZE = pip_size  # scoped within this call

    ny = _as_ny(now)

    # ── price + range context ────────────────────────────────
    w1 = windows.get((symbol, "1m"))
    bars1 = [b for b in w1.bars() if b.ny_time <= ny] if w1 else []
    price = float(bars1[-1].close) if bars1 else 0.0

    sp = SessionProfile()
    bounds = sp.trading_day_bounds(ny)
    if bounds is not None:
        day_open, day_close = bounds
        day_bars = [b for b in bars1 if day_open <= b.ny_time < day_close]
        trading_day = SessionCalendar.trading_day_date(ny)
    else:
        day_bars = []
        trading_day = ny.date()

    today_high = max((b.high for b in day_bars), default=price)
    today_low  = min((b.low  for b in day_bars), default=price)
    span = today_high - today_low
    range_pos = 0.5 if span <= 0 else max(0.0, min(1.0, (price - today_low) / span))

    prof = sp.at(ny)
    session_str = prof.current_session.value if prof.current_session else None

    # ── build pools ──────────────────────────────────────────
    pools: list[LiquidityPool] = []
    pools += _from_swings(windows, symbol, ny, price)
    pools += _from_sessions(windows, symbol, ny, price)
    pools += _from_prior_day(windows, symbol, ny, price)
    pools += _from_round_ladder(price)
    pools += _from_equal_extremes(windows, symbol, ny, price)

    # ── classify TAKEN / TESTED ──────────────────────────────
    pools = _mark_taken(pools, windows, symbol, ny)

    # ── bucket horizons ──────────────────────────────────────
    sa, sb, ma_, mb, la, lb = _bucket(pools, price)

    # ── equal-H/L nearest-open snapshots ─────────────────────
    eq_highs = [p for p in pools if p.source == "EQUAL_HIGHS" and p.state == "OPEN"]
    eq_lows  = [p for p in pools if p.source == "EQUAL_LOWS"  and p.state == "OPEN"]
    eh_near = min(eq_highs, key=lambda p: abs(p.price - price)) if eq_highs else None
    el_near = min(eq_lows,  key=lambda p: abs(p.price - price)) if eq_lows  else None

    taken_today = [
        p for p in pools
        if p.state == "TAKEN" and p.taken_at is not None
        and p.taken_at >= (bounds[0] if bounds else ny)
    ]

    return LiquiditySnapshot(
        now=ny, price=price, trading_day=trading_day, session=session_str,
        today_high=today_high, today_low=today_low, range_position=range_pos,
        short_term_above=sa, short_term_below=sb,
        medium_term_above=ma_, medium_term_below=mb,
        long_term_above=la, long_term_below=lb,
        equal_highs_near=eh_near, equal_lows_near=el_near,
        pools=pools, taken_today=taken_today,
    )


__all__ = [
    "LiquidityPool", "LiquiditySnapshot",
    "liquidity_measure",
    "SWING_TFS", "TF_WEIGHT", "SESSION_WEIGHT",
    "PRIOR_DAY_WEIGHT", "ROUND_WEIGHT", "EQUAL_EXTREME_WEIGHT",
    "DECAY_CURRENT_MAX", "DECAY_INTERMEDIATE_MAX", "DECAY_AGING_MAX",
]




## BLUF

Treat **liquidity** and **quads** as observation systems first—not direct trade-entry systems.

```text
Liquidity tracker:
    identifies likely stop/interest areas;
    records when price approaches, sweeps, rejects, or accepts through them.

Quad tracker:
    identifies where Gold is trading inside a fixed 1,000-point block;
    records transitions, dwell time, compression, rejection, or expansion.

Decision engine:
    later combines confirmed liquidity behavior + MSS + consolidation + legs.
```

Do not let either module create orders until you have replay logs showing that the observations are useful.

---

# 1. What liquidity means in ICT-style logic

There are two meanings of liquidity.

## Real market liquidity

Real liquidity is actual buy/sell interest available in the market:

```text
limit orders
market orders
order-book depth
volume at price
```

Your OHLC candle data does **not** show the complete order book. Tick volume is not the same as actual resting liquidity.

So you cannot truthfully say:

```text
"There were exactly 500 buy-stop orders above this high."
```

---

## ICT-style liquidity

In ICT-style analysis, “liquidity” usually means:

> Price areas where traders are likely to have stops, entries, or pending breakout orders.

These are **probable liquidity pools**, inferred from visible structure.

Example:

```text
Several visible equal highs at 100.

Possible orders above 100:
    - stop losses from traders who sold near 100;
    - buy-stop breakout entries;
    - stop losses from traders who remain short.

ICT-style name:
    buy-side liquidity above 100.
```

The opposite:

```text
Several visible equal lows at 80.

Possible orders below 80:
    - stop losses from traders who bought near 80;
    - sell-stop breakout entries;
    - stop losses from long positions.

ICT-style name:
    sell-side liquidity below 80.
```

---

# 2. Main liquidity forms to track

## A. Buy-side liquidity — BSL

Buy-side liquidity is usually above visible highs.

```text
Previous high
Swing high
Equal highs
Session high
Previous day high
Previous week high
```

Example:

```text
High 1 = 100
High 2 = 100.2
High 3 = 99.9

Liquidity pool:
    approximately 100

Direction:
    above price

Type:
    buy-side liquidity
```

---

## B. Sell-side liquidity — SSL

Sell-side liquidity is usually below visible lows.

```text
Previous low
Swing low
Equal lows
Session low
Previous day low
Previous week low
```

Example:

```text
Low 1 = 80
Low 2 = 80.1
Low 3 = 79.9

Liquidity pool:
    approximately 80

Direction:
    below price

Type:
    sell-side liquidity
```

---

## C. Internal liquidity

Internal liquidity is inside the current working range.

Example:

```text
Range:
    low = 80
    high = 100

Internal swing:
    high = 92
```

The high at `92` is internal liquidity because it sits inside the larger `80–100` range.

A break above `92` may matter for local/internal MSS, but it is less important than breaking above the range high at `100`.

---

## D. External liquidity

External liquidity is outside the current larger range.

Example:

```text
Range:
    low = 80
    high = 100

Liquidity above range:
    high = 105

Liquidity below range:
    low = 75
```

These are external targets.

```text
Above 100:
    external buy-side liquidity.

Below 80:
    external sell-side liquidity.
```

Your internal/external MSS idea matches this concept well.

---

## E. Equal highs and equal lows

Equal highs/lows are one of the clearest ICT-style liquidity observations.

Example equal highs:

```text
High at index 100 = 100.00
High at index 140 = 100.05
High at index 180 = 99.98
```

If the allowed tolerance is `0.10`:

```text
All three are treated as an equal-high liquidity pool.
```

Store:

```text
pool price: 100.01
side: buy-side
touch count: 3
source indexes: 100, 140, 180
```

The same logic applies to equal lows.

---

## F. Previous period highs and lows

Useful fixed levels include:

```text
previous day high
previous day low
previous week high
previous week low
previous month high
previous month low
```

Example:

```text
Previous day high = 4,620
Current price = 4,590
```

That previous-day high is a potential buy-side liquidity target.

These are useful because many participants see the same levels.

---

## G. Session highs and lows

For intraday work, record:

```text
Asia session high/low
London session high/low
New York session high/low
London opening range high/low
New York opening range high/low
```

Example:

```text
Asia high = 4,600
Asia low  = 4,570

London pushes above 4,600,
then closes back below 4,600.
```

That can be recorded as a possible buy-side liquidity sweep.

Session definitions must be explicit and use your candle Unix time / timezone rules consistently.

---

## H. Swing liquidity

Your existing fractal system already gives you this.

```text
Fractal swing high:
    possible buy-side liquidity above it.

Fractal swing low:
    possible sell-side liquidity below it.
```

Use compressed swings for cleaner levels:

```python
result.compressed
```

Do not build liquidity pools from every raw candle high/low.

---

## I. Inducement

In ICT-style language, inducement is a smaller obvious structure point that may attract traders before price moves toward a larger liquidity target.

Example:

```text
Major high: 100
Smaller internal high: 92
Current price: 88
```

Price may break `92`, attract breakout buyers, then continue toward or reverse from the larger high near `100`.

This is a useful concept, but it is subjective. Do not make it a trade rule until you can define it clearly in data.

For now, record it as:

```text
internal swing liquidity
```

rather than trying to label every internal high as inducement.

---

## J. Liquidity sweep / raid

A liquidity sweep happens when price trades through a known level.

Example bullish reversal context:

```text
Sell-side liquidity level: 80

Candle:
    open  = 83
    high  = 84
    low   = 77
    close = 82
```

Price traded below `80`:

```text
low = 77
```

But closed back above `80`:

```text
close = 82
```

This can be recorded as:

```text
sell-side liquidity swept
```

It is not automatically a BUY signal.

You still want later confirmation, such as:

```text
bullish MSS
or
upward consolidation exit
or
strong displacement through a swing high
```

---

## K. Liquidity acceptance versus rejection

This is very important.

### Sweep and rejection

```text
Liquidity low = 80

Candle low = 77
Candle close = 82
```

Price went below the level but returned above it.

Possible interpretation:

```text
sell-side liquidity sweep / rejection
```

### Break and acceptance

```text
Liquidity low = 80

Candle 1 close = 78
Candle 2 close = 76
```

Price breaks below and holds below.

Possible interpretation:

```text
sell-side liquidity taken;
price accepted below the level;
bearish continuation may be active.
```

Your consolidation logic already uses a similar rule:

```text
two same-side closes outside a range
```

You can reuse that thinking for liquidity acceptance.

---

# 3. How to measure liquidity with your current system

Create a `LiquidityLevel` object.

```python
@dataclass(frozen=True)
class LiquidityLevel:
    level_id: str

    symbol: str
    tf: str

    side: str                    # "buy_side" | "sell_side"
    source_type: str             # "swing_high" | "swing_low" | "equal_highs" | ...

    price: float
    tolerance: float

    source_indexes: tuple[int, ...]
    source_unix_times: tuple[int, ...]

    touch_count: int
    created_unix: int

    state: str                   # active | swept | accepted | expired
    swept_index: int | None = None
    swept_unix: int | None = None
    swept_price: float | None = None
```

Example:

```python
LiquidityLevel(
    level_id="XAUUSDm:15m:equal_highs:4200",
    symbol="XAUUSDm",
    tf="15m",
    side="buy_side",
    source_type="equal_highs",
    price=4620.0,
    tolerance=0.50,
    source_indexes=(4100, 4150, 4200),
    source_unix_times=(..., ..., ...),
    touch_count=3,
    created_unix=...,
    state="active",
)
```

---

# 4. Suggested liquidity event lifecycle

```text
ACTIVE
    ↓
TOUCHED
    ↓
SWEPT
    ├── rejected back inside / below level
    └── accepted beyond level
```

Suggested event kinds:

```text
liquidity_level_created
liquidity_level_touched
liquidity_swept
liquidity_rejected
liquidity_accepted
liquidity_expired
```

Example bullish sequence:

```text
Sell-side liquidity identified at 4,570.
    ↓
Price trades to 4,564.
    ↓
Price closes back above 4,570.
    ↓
Liquidity rejected.
    ↓
Bullish MSS confirms above internal swing high.
    ↓
Potential BUY decision evidence.
```

---

# 5. How liquidity should support decisions

Liquidity should not independently decide:

```text
BUY
SELL
```

It should improve or weaken the confidence of another confirmed event.

Example BUY evidence:

```text
Sell-side liquidity swept below 4,570.
Price closed back above 4,570.
Bullish MSS confirmed.
15m consolidation exited upward.
```

Possible decision output:

```text
BUY
reason:
    sell-side liquidity sweep + bullish MSS + upward consolidation exit
```

Example where you should avoid a BUY:

```text
Sell-side liquidity at 4,570.
Price closes below 4,570 twice.
No bullish MSS.
No upward consolidation exit.
```

Possible decision output:

```text
WAIT
reason:
    sell-side liquidity was accepted below; no bullish reversal confirmation
```

---

# 6. Your quads system: what it is

Your quad idea is not standard ICT terminology. It is a separate Gold-specific geometric framework.

That is acceptable—but treat it as a **custom XAUUSD hypothesis**, not as established ICT doctrine.

Your current design divides every 1,000-price block into four unequal zones:

```text
Q1: 0–200
Q2: 200–500
Q3: 500–800
Q4: 800–1000
```

Example for Gold price between `4,000` and `5,000`:

```text
Q1: 4,000–4,200
Q2: 4,200–4,500
Q3: 4,500–4,800
Q4: 4,800–5,000
```

Your quad system then asks:

```text
Did Gold enter a new quadrant?
Did it expand into the next quadrant?
Did it return to the prior quadrant?
Did it compress around a boundary?
Did it oscillate around a level?
Did it reach a directional Fibonacci zone?
```

That can become useful context for Gold analysis.

---

# 7. Key issues to fix before using quads

## A. Do not define a second `Candle`

Your quad file currently defines:

```python
@dataclass
class Candle:
```

Do not do that.

Use the project-wide Candle:

```python
from src.data_structures.structures import Candle
```

Your existing Candle already provides:

```text
index
symbol
timeframe
unix_time
utc_time
ny_time
open
high
low
close
tick_volume
```

This lets quads connect cleanly to Layer 0, events, logs, and replay.

---

## B. Fix the Fibonacci key typo

Current:

```python
"30Z%": 0.30
```

Fix:

```python
"30%": 0.30
```

---

## C. Remove or use unused configuration

Current:

```python
BOUNDARIES = (0, 200, 500, 800)
MAPPING = {0: 200, 200: 300, 500: 300, 800: 200}
```

`MAPPING` is currently not used.

Either remove it or use it to define quadrant widths consistently.

A clearer configuration is:

```python
QUADRANT_BOUNDARIES = (0, 200, 500, 800, 1000)
```

Then derive the ranges:

```text
Q1: 0–200
Q2: 200–500
Q3: 500–800
Q4: 800–1000
```

Keep the boundaries in one place.

---

## D. Fix Pattern C documentation

Pattern C says:

```text
±20% of the key level
```

But the code does this:

```python
offset = current_quadrant.range * 0.20
```

That is:

> ±20% of the quadrant width around the key level.

That is the correct documentation.

---

## E. Pattern D needs validation before production

Pattern D currently tightens its range dynamically using the latest price.

That may create a range that follows price too closely rather than measuring genuine compression.

Example concern:

```text
Price moves from 4,600 to 4,610.
Dynamic bounds tighten around 4,610.

Price moves to 4,620.
The old dynamic range is now very tight,
so price may look like it broke out simply because the range moved.
```

Do not use Pattern D as a decision trigger yet.

First log:

```text
initial range
dynamic range
bar count
inside count
outside streak
final direction
what happened after exit
```

Then compare it against your new consolidation tracker.

---

## F. Pattern E has directional logic to test

Pattern E uses conditions such as:

```python
if price >= mid_level:
```

and:

```python
if price <= reset_zone:
```

Those conditions may not behave correctly for both upward and downward directional Fibonacci ranges.

Test upward and downward examples separately before using it.

---

# 8. Two-day plan of action

## Day 1 — Define and log liquidity observations

### Goal

Build a simple liquidity tracker that produces facts, not trades.

### Work

1. Create:

```text
src/logic/liquidity.py
```

2. Use existing compressed swings:

```python
result.compressed
```

3. Start with only four liquidity sources:

```text
swing highs
swing lows
equal highs
equal lows
```

4. Create events:

```text
liquidity_level_created
liquidity_swept
liquidity_rejected
liquidity_accepted
```

5. Use closed candles only.

6. Store:

```text
symbol
timeframe
level price
side
source swing indexes
source Unix times
touch count
sweep candle index/Unix
state
```

### Do not add yet

```text
session highs/lows
previous day/week levels
order blocks
fair value gaps
inducement classification
trade entries
```

### Day 1 success condition

You can read a log entry like:

```text
sell-side liquidity created:
  XAUUSDm / 15m
  level=4570.00
  source=swing lows
  source indexes=300, 340
  touch count=2

sell-side liquidity swept:
  sweep candle index=360
  low=4565.00
  close=4574.00

liquidity rejected:
  candle closed back above 4570.00
```

---

## Day 2 — Refactor quads into your pipeline language

### Goal

Make quads compatible with your shared Candle, rolling Window, replay, and logging system.

### Work

1. Move quad logic into:

```text
src/logic/quads.py
```

2. Remove the local `Candle` dataclass.

3. Import the shared Candle:

```python
from src.data_structures.structures import Candle
```

4. Fix:

```python
"30Z%" → "30%"
```

5. Replace unused configuration with one source of truth:

```python
QUADRANT_BOUNDARIES = (0, 200, 500, 800, 1000)
```

6. Build only a basic `QuadTracker` first:

```text
current quadrant
previous quadrant
quadrant change
entry Unix time
dwell time
direction of transition
```

7. Emit simple events:

```text
quadrant_entered
quadrant_exited
quadrant_returned
```

8. Log results across six months of Gold data.

### Do not add all patterns immediately

Start with:

```text
quad transition
dwell time
return to prior quadrant
```

Then compare what actually happens.

---

# 9. Day 3, if Day 1 and Day 2 results look useful

Compare observations instead of trading them.

Build a report that asks:

```text
When Gold sweeps sell-side liquidity:
    how often does bullish MSS follow?

When Gold exits a consolidation upward:
    how often does it enter/hold the next quad?

When Gold enters Q3:
    how often does it return to Q2?

When a liquidity sweep happens near a quad boundary:
    does it produce stronger MSS/consolidation outcomes?
```

This is how you decide whether quads add useful information beyond your existing:

```text
fractals
legs
MSS
consolidation
```

---

# Recommended future decision use

Eventually, a strong BUY setup could look like:

```text
1. Sell-side liquidity is identified below a swing low.
2. Price sweeps below that liquidity.
3. Price rejects back above the level.
4. Bullish MSS confirms.
5. Consolidation exits upward.
6. Gold is in a favorable quad/zone.
7. Risk/reward is valid.
```

But build it in this order:

```text
liquidity observation
→ liquidity event logging
→ historical outcome review
→ quad observation
→ comparison report
→ strategy signal
→ decision score
```

Do not begin with:

```text
quad entered → BUY
```

or:

```text
liquidity sweep → BUY
```

Those are observations. MSS, consolidation, and later decision rules provide the confirmation.








