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