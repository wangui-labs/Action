# src/logic/profile.py
"""
SessionProfile — time + session-range layer (NO order-flow logic).

Two responsibilities:
  1. TIME  — answer "what trading day / session / market state is it?"
             for any NY datetime. Pure, backtest-safe.
  2. RANGE — given a candle DataFrame and a `now`, return the price range
             of a session *as of now* (never reading future bars).

Trading-day model (NY time)
───────────────────────────
A trading day is named by the day it CLOSES on:

    Sun 18:00 → Mon 17:00  =  MONDAY
    Mon 18:00 → Tue 17:00  =  TUESDAY
    Tue 18:00 → Wed 17:00  =  WEDNESDAY
    Wed 18:00 → Thu 17:00  =  THURSDAY
    Thu 18:00 → Fri 17:00  =  FRIDAY
    Fri 17:00 → Sun 18:00  =  WEEKEND (closed)

Opening price = open of the 18:00 candle that starts the trading day.

Session flow inside a trading day (NY time)
───────────────────────────────────────────
    18:00–21:00   (unnamed)     tradable
    21:00–00:00   ASIAN         tradable
    00:00–02:00   (unnamed)     tradable
    02:00–05:00   LONDON        tradable
    05:00–08:00   (unnamed)     tradable
    08:00–11:30   NY_AM         tradable
    11:30–12:00   (unnamed)     tradable
    12:00–13:30   NY_LUNCH      tradable
    13:30–16:00   NY_PM         tradable
    16:00–17:00   (unnamed)     tradable
    17:00–18:00   REBALANCE     market rebalancing the books
    18:00         new trading day

Unnamed gaps are NOT closed — the market is open, there is just no
named session, so `current_session is None`.

Self-contained
──────────────
KillZone / KillZones are defined HERE. This file does not import
src.public.enums (that module does not exist in this project).
Trading-day roll delegates to src.pipeline.time.SessionCalendar.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from enum import Enum
from typing import Optional

import pandas as pd

from src.pipeline.time import NY, SessionCalendar


# ═══════════════════════════════════════════════════════════════════
# KILLZONES  (self-contained — not imported from src.public.enums)
# ═══════════════════════════════════════════════════════════════════
#
# Killzones are NARROWER than sessions; they mark the intraday windows
# where liquidity is expected to be taken. They are independent of the
# session windows above and may overlap multiple sessions.
#
# Times are NY. Edit here if the killzone model changes.
# ═══════════════════════════════════════════════════════════════════

class KillZone(str, Enum):
    ASIA_KZ    = "ASIA_KZ"
    LONDON_KZ  = "LONDON_KZ"
    NY_AM_KZ   = "NY_AM_KZ"
    NY_PM_KZ   = "NY_PM_KZ"
    NO_TRADE   = "NO_TRADE"


class _KZWindow:
    __slots__ = ("start", "end")
    def __init__(self, start: time, end: time) -> None:
        self.start = start
        self.end = end


class KillZones:
    """Static killzone windows (NY time). Edit to taste."""
    ASIA_KZ   = _KZWindow(time(20, 0), time(0, 0))
    LONDON_KZ = _KZWindow(time(2, 0),  time(5, 0))
    NY_AM_KZ  = _KZWindow(time(8, 0),  time(11, 0))
    NY_PM_KZ  = _KZWindow(time(13, 30), time(16, 0))


# ═══════════════════════════════════════════════════════════════════
# SESSION VOCABULARY
# ═══════════════════════════════════════════════════════════════════

class SessionName(str, Enum):
    ASIAN     = "ASIAN"
    LONDON    = "LONDON"
    NY_AM     = "NY_AM"
    NY_LUNCH  = "NY_LUNCH"
    NY_PM     = "NY_PM"
    REBALANCE = "REBALANCE"


class MarketState(str, Enum):
    OPEN      = "OPEN"
    REBALANCE = "REBALANCE"
    WEEKEND   = "WEEKEND"


# ═══════════════════════════════════════════════════════════════════
# STATIC WINDOWS
# ═══════════════════════════════════════════════════════════════════

SESSION_WINDOWS: dict[SessionName, tuple[time, time]] = {
    SessionName.ASIAN:     (time(21, 0),  time(0, 0)),
    SessionName.LONDON:    (time(2, 0),   time(5, 0)),
    SessionName.NY_AM:     (time(8, 0),   time(11, 30)),
    SessionName.NY_LUNCH:  (time(12, 0),  time(13, 30)),
    SessionName.NY_PM:     (time(13, 30), time(16, 0)),
    SessionName.REBALANCE: (time(17, 0),  time(18, 0)),
}

DAY_OPEN_T  = time(18, 0)
DAY_CLOSE_T = time(17, 0)


# ═══════════════════════════════════════════════════════════════════
# RESULT TYPES
# ═══════════════════════════════════════════════════════════════════

@dataclass(frozen=True, slots=True)
class ProfileSnapshot:
    ny_time: datetime
    trading_date: date
    trading_day_name: str
    trading_week_id: tuple[int, int]

    market_state: MarketState
    is_market_open: bool

    current_session: Optional[SessionName]
    session_elapsed_fraction: float

    current_killzone: KillZone
    in_killzone: bool

    day_open_time: Optional[datetime]
    day_close_time: Optional[datetime]
    day_elapsed_fraction: float


@dataclass(frozen=True, slots=True)
class SessionRange:
    """
    As-of-`now` price range for one session. Only bars with
    ny_time <= now contribute, so this is replay-safe.
    """
    session: SessionName
    start: datetime
    end: datetime
    high: float
    low: float
    open: float
    close: float
    bars: int
    complete: bool          # True if `now` is past the session's end


# ═══════════════════════════════════════════════════════════════════
# PROFILE
# ═══════════════════════════════════════════════════════════════════

class SessionProfile:
    """Stateless. Construct once; call `at(now)` / range helpers per bar."""

    SESSION_WINDOWS = SESSION_WINDOWS
    DAY_OPEN_T      = DAY_OPEN_T
    DAY_CLOSE_T     = DAY_CLOSE_T

    # ── window math ───────────────────────────────────────────────

    @staticmethod
    def _in_window(t: time, start: time, end: time) -> bool:
        if start <= end:
            return start <= t < end
        return t >= start or t < end

    @staticmethod
    def _fraction_in_window(t: time, start: time, end: time) -> float:
        if not SessionProfile._in_window(t, start, end):
            return 0.0
        s = start.hour * 3600 + start.minute * 60 + start.second
        e = end.hour   * 3600 + end.minute   * 60 + end.second
        n = t.hour     * 3600 + t.minute     * 60 + t.second
        if e <= s:
            e += 24 * 3600
            if n < s:
                n += 24 * 3600
        span = e - s
        return 0.0 if span <= 0 else max(0.0, min(1.0, (n - s) / span))

    # ── market / day state ────────────────────────────────────────

    @staticmethod
    def _is_weekend(ny: datetime) -> bool:
        wd, t = ny.weekday(), ny.time()
        if wd == 4 and t >= DAY_CLOSE_T:   # Fri ≥ 17:00
            return True
        if wd == 5:                        # Sat
            return True
        if wd == 6 and t < DAY_OPEN_T:     # Sun < 18:00
            return True
        return False

    @staticmethod
    def _market_state(ny: datetime) -> MarketState:
        if SessionProfile._is_weekend(ny):
            return MarketState.WEEKEND
        if DAY_CLOSE_T <= ny.time() < DAY_OPEN_T:
            return MarketState.REBALANCE
        return MarketState.OPEN

    @staticmethod
    def _raw_day_bounds(ny: datetime) -> tuple[datetime, datetime]:
        if ny.time() >= DAY_OPEN_T:
            open_dt  = ny.replace(hour=18, minute=0, second=0, microsecond=0)
            close_dt = open_dt + timedelta(hours=23)
        else:
            close_dt = ny.replace(hour=17, minute=0, second=0, microsecond=0)
            open_dt  = close_dt - timedelta(hours=23)
        return open_dt, close_dt

    @staticmethod
    def _day_fraction(ny, open_dt, close_dt) -> float:
        span = (close_dt - open_dt).total_seconds()
        if span <= 0:
            return 0.0
        return max(0.0, min(1.0, (ny - open_dt).total_seconds() / span))

    # ── session / killzone selection ──────────────────────────────

    @staticmethod
    def _current_session(
        ny: datetime, state: MarketState,
    ) -> tuple[Optional[SessionName], float]:
        if state == MarketState.REBALANCE:
            frac = SessionProfile._fraction_in_window(
                ny.time(), DAY_CLOSE_T, DAY_OPEN_T,
            )
            return SessionName.REBALANCE, frac
        if state == MarketState.WEEKEND:
            return None, 0.0
        t = ny.time()
        for name, (start, end) in SESSION_WINDOWS.items():
            if name == SessionName.REBALANCE:
                continue
            if SessionProfile._in_window(t, start, end):
                return name, SessionProfile._fraction_in_window(t, start, end)
        return None, 0.0

    @staticmethod
    def _current_killzone(
        ny: datetime, state: MarketState,
    ) -> tuple[KillZone, bool]:
        if state != MarketState.OPEN:
            return KillZone.NO_TRADE, False
        t = ny.time()
        for kz in KillZone:
            if kz == KillZone.NO_TRADE:
                continue
            w = getattr(KillZones, kz.name, None)
            if w is None:
                continue
            if SessionProfile._in_window(t, w.start, w.end):
                return kz, True
        return KillZone.NO_TRADE, False

    # ── public: time snapshot ─────────────────────────────────────

    def at(self, now: datetime) -> ProfileSnapshot:
        ny = now.astimezone(NY) if now.tzinfo is not None else now.replace(tzinfo=NY)
        state = self._market_state(ny)
        session, sfrac = self._current_session(ny, state)
        kz, in_kz = self._current_killzone(ny, state)

        if state == MarketState.WEEKEND:
            trading_date = ny.date()
            day_name     = "Weekend"
            week_id      = SessionCalendar.trading_week_id(ny)
            open_dt = close_dt = None
            dfrac = 0.0
        else:
            trading_date = SessionCalendar.trading_day_date(ny)
            day_name     = SessionCalendar.trading_day_name(ny)
            week_id      = SessionCalendar.trading_week_id(ny)
            open_dt, close_dt = self._raw_day_bounds(ny)
            dfrac = self._day_fraction(ny, open_dt, close_dt)

        return ProfileSnapshot(
            ny_time=ny,
            trading_date=trading_date,
            trading_day_name=day_name,
            trading_week_id=week_id,
            market_state=state,
            is_market_open=(state == MarketState.OPEN),
            current_session=session,
            session_elapsed_fraction=sfrac,
            current_killzone=kz,
            in_killzone=in_kz,
            day_open_time=open_dt,
            day_close_time=close_dt,
            day_elapsed_fraction=dfrac,
        )

    # ── public: day bounds (liquidity uses this) ──────────────────

    def trading_day_bounds(
        self, now: datetime,
    ) -> Optional[tuple[datetime, datetime]]:
        ny = now.astimezone(NY) if now.tzinfo is not None else now.replace(tzinfo=NY)
        if self._is_weekend(ny):
            return None
        return self._raw_day_bounds(ny)

    # ── public: session range as-of `now` ─────────────────────────

    def session_range(
        self,
        df: pd.DataFrame,
        now: datetime,
        session: SessionName,
    ) -> Optional[SessionRange]:
        """
        Price range of `session` within the trading day that contains
        `now`, using ONLY bars with ny_time <= now. Replay-safe.

        Returns None if:
          - weekend / no current trading day
          - session is REBALANCE (not a tradable range)
          - session has not started by `now`
          - no bars fall in the session window yet
        """
        if session == SessionName.REBALANCE:
            return None

        ny = now.astimezone(NY) if now.tzinfo is not None else now.replace(tzinfo=NY)
        bounds = self.trading_day_bounds(ny)
        if bounds is None:
            return None
        day_open, day_close = bounds

        start_t, end_t = SESSION_WINDOWS[session]
        sess_start = datetime.combine(day_open.date(), start_t, tzinfo=NY)
        sess_end   = datetime.combine(day_open.date(), end_t,   tzinfo=NY)
        if start_t > end_t:                 # wrap (e.g. ASIAN 21→00)
            sess_end += timedelta(days=1)
        # ASIAN 21:00 on the 18:00-day is on day_open.date(); midnight end
        # rolls to the next calendar day — handled above.
        if sess_start < day_open:
            sess_start += timedelta(days=1)
            sess_end   += timedelta(days=1)

        # session must have started by `now`
        if ny < sess_start:
            return None

        # as-of slice: never read future bars
        upper = min(ny, sess_end)
        window = df[(df["ny_time"] >= sess_start) & (df["ny_time"] <= upper)]
        if window.empty:
            return None

        return SessionRange(
            session=session,
            start=sess_start,
            end=sess_end,
            high=float(window["high"].max()),
            low=float(window["low"].min()),
            open=float(window.iloc[0]["open"]),
            close=float(window.iloc[-1]["close"]),
            bars=int(len(window)),
            complete=(ny >= sess_end),
        )

    def session_ranges_as_of(
        self,
        df: pd.DataFrame,
        now: datetime,
    ) -> dict[SessionName, SessionRange]:
        """
        All named sessions that have started by `now`, on the current
        trading day. Sessions that haven't started yet are absent — no
        look-ahead.
        """
        out: dict[SessionName, SessionRange] = {}
        for name in SESSION_WINDOWS:
            if name == SessionName.REBALANCE:
                continue
            rng = self.session_range(df, now, name)
            if rng is not None:
                out[name] = rng
        return out


# Convenience singletons / module-level imports for liquidity.
session_profile = SessionProfile()

def at(now: datetime) -> ProfileSnapshot:
    return session_profile.at(now)

def trading_day_bounds(now: datetime):
    return session_profile.trading_day_bounds(now)

def session_range(df, now, session):
    return session_profile.session_range(df, now, session)

def session_ranges_as_of(df, now):
    return session_profile.session_ranges_as_of(df, now)


__all__ = [
    "SessionProfile", "ProfileSnapshot", "SessionRange",
    "SessionName", "MarketState",
    "KillZone", "KillZones",
    "SESSION_WINDOWS", "DAY_OPEN_T", "DAY_CLOSE_T",
    "session_profile",
    "at", "trading_day_bounds", "session_range", "session_ranges_as_of",
]