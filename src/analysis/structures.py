# src/analysis/structures.py
"""
Analysis output structures.

Every dataclass that `Analysis` produces or consumes lives here, so the
pipeline driver (`analysis.py`) is nothing but orchestration — no type
definitions inline. This keeps `analysis.py` horizontal and easy to scan.

Layout
──────
  1.  Section outputs — one dataclass per pipeline section
  2.  `Interpretation` — aggregate of all sections
  3.  `Decision` — the final output
  4.  `SetupSink` — protocol
  5.  `__all__`

Design rules
────────────
  • Every section output is `@dataclass(frozen=True, slots=True)`.
  • Every section output has an `empty()` / default instance, so the
    pipeline can fall back gracefully when a section has no data.
  • `from_snapshot()` classmethods are the ONLY conversion points from
    a logic-layer snapshot into an analysis-layer output. Section
    functions in `analysis.py` do nothing but call these.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Protocol


# ═══════════════════════════════════════════════════════════════════
# 1. SECTION OUTPUTS
# ═══════════════════════════════════════════════════════════════════


@dataclass(frozen=True, slots=True)
class FractalOutput:
    """Section 4 — fractal swing structure across all timeframes."""
    nodes: list                = field(default_factory=list)
    pairs: list                = field(default_factory=list)
    valid_extremes: list       = field(default_factory=list)
    summary: str               = ""


@dataclass(frozen=True, slots=True)
class MSSOutput:
    """
    Section 5 — 4-step structure shift on the 15m reference TF.

    Bullish:  LL → break above the swing high that preceded the prior low.
    Bearish:  HH → break below the swing low that preceded the prior high.
    """
    detected: bool             = False
    direction: str             = "none"

    trigger_price: float       = 0.0
    trigger_index: int         = -1

    broken_swing_index: int    = -1
    broken_swing_price: float  = 0.0

    reference_price: float     = 0.0
    reference_index: int       = -1

    break_candle_index: int    = -1
    break_close: float         = 0.0
    break_distance_atr: float  = 0.0
    minutes_since_break: float = -1.0

    last_high_price: Optional[float] = None
    last_low_price: Optional[float]  = None
    reason: str                = ""


@dataclass(frozen=True, slots=True)
class MAOutput:
    """Section 5.2 — weighted multi-TF MA trend."""
    direction: str                     = "neutral"
    confidence: float                  = 0.0
    bull_score: float                  = 0.0
    bear_score: float                  = 0.0
    weighted_score: float              = 0.0
    band: str                          = "mixed"
    per_tf_direction: dict             = field(default_factory=dict)
    higher_tf_alignment: str           = "unknown"
    reason: str                        = ""


@dataclass(frozen=True, slots=True)
class FVGOutput:
    """Section 5.5 — fair value gaps (open, decayed)."""
    above: list                     = field(default_factory=list)
    below: list                     = field(default_factory=list)
    straddling: list                = field(default_factory=list)
    nearest_above: Optional[object] = None
    nearest_below: Optional[object] = None
    count_open: int                 = 0
    current_price: float            = 0.0


@dataclass(frozen=True, slots=True)
class ConsolidationOutput:
    """Section 5.6 — consolidation state for one (symbol, tf)."""
    tracker:      Optional[object] = None      # ConsolidationTracker
    active_range: Optional[object] = None      # ConsolidationRecord
    is_ranging:   bool             = False
    last_event:   Optional[object] = None      # ConsolidationEvent

    @property
    def range_low(self) -> Optional[float]:
        return self.active_range.range_low if self.active_range else None

    @property
    def range_high(self) -> Optional[float]:
        return self.active_range.range_high if self.active_range else None

    @property
    def zone(self) -> Optional[str]:
        return self.active_range.zone if self.active_range else None

    @property
    def just_formed(self) -> bool:
        return self.last_event is not None and self.last_event.kind == "formed"

    @property
    def just_exited(self) -> bool:
        return self.last_event is not None and self.last_event.kind == "exited"


@dataclass(frozen=True, slots=True)
class LiquidityOutput:
    """
    Section 6 — positioned liquidity map.

    Carries the full `LiquiditySnapshot` context (current price / range /
    session) plus the horizon-bucketed forward targets. The bias/target
    layer reads `short_term_*` + `medium_term_*` directly.
    """
    # current context
    price:            float           = 0.0
    trading_day:      Optional[object] = None      # datetime.date
    session:          Optional[str]    = None
    today_high:       float            = 0.0
    today_low:        float            = 0.0
    range_position:   float            = 0.5

    # horizon buckets (the forward prediction)
    short_term_above:  Optional[object] = None     # LiquidityPool
    short_term_below:  Optional[object] = None
    medium_term_above: list             = field(default_factory=list)
    medium_term_below: list             = field(default_factory=list)
    long_term_above:   list             = field(default_factory=list)
    long_term_below:   list             = field(default_factory=list)

    # equal-H/L magnets
    equal_highs_near: Optional[object] = None
    equal_lows_near:  Optional[object] = None

    # full lists
    pools:        list = field(default_factory=list)
    taken_today:  list = field(default_factory=list)

    @classmethod
    def from_snapshot(cls, snap: Optional[object]) -> "LiquidityOutput":
        if snap is None:
            return cls()
        return cls(
            price=snap.price,
            trading_day=snap.trading_day,
            session=snap.session,
            today_high=snap.today_high,
            today_low=snap.today_low,
            range_position=snap.range_position,
            short_term_above=snap.short_term_above,
            short_term_below=snap.short_term_below,
            medium_term_above=snap.medium_term_above,
            medium_term_below=snap.medium_term_below,
            long_term_above=snap.long_term_above,
            long_term_below=snap.long_term_below,
            equal_highs_near=snap.equal_highs_near,
            equal_lows_near=snap.equal_lows_near,
            pools=snap.pools,
            taken_today=snap.taken_today,
        )


@dataclass(frozen=True, slots=True)
class ProfileOutput:
    """
    Section 7 — time/session state (no price ranges).

    Price ranges live in `LiquidityOutput`. This section answers only
    *"what time / session / market state is it, and where are we in it?"*
    """
    trading_date:             Optional[object] = None      # datetime.date
    trading_day_name:         str              = ""
    trading_week_id:          Optional[tuple]  = None
    market_state:             str              = ""
    is_market_open:           bool             = False
    current_session:          Optional[str]    = None
    session_elapsed_fraction: float            = 0.0
    current_killzone:         Optional[str]    = None
    in_killzone:              bool             = False
    day_open_time:            Optional[object] = None      # datetime
    day_close_time:           Optional[object] = None
    day_elapsed_fraction:     float            = 0.0

    @classmethod
    def from_snapshot(cls, snap: Optional[object]) -> "ProfileOutput":
        if snap is None:
            return cls()
        return cls(
            trading_date=snap.trading_date,
            trading_day_name=snap.trading_day_name,
            trading_week_id=snap.trading_week_id,
            market_state=snap.market_state.value,
            is_market_open=snap.is_market_open,
            current_session=(snap.current_session.value
                             if snap.current_session else None),
            session_elapsed_fraction=snap.session_elapsed_fraction,
            current_killzone=(snap.current_killzone.value
                              if snap.current_killzone else None),
            in_killzone=snap.in_killzone,
            day_open_time=snap.day_open_time,
            day_close_time=snap.day_close_time,
            day_elapsed_fraction=snap.day_elapsed_fraction,
        )


@dataclass(frozen=True, slots=True)
class LevelsOutput:
    """Section 8 — S/R levels."""
    levels: list               = field(default_factory=list)
    nearest_support: Optional[float]    = None
    nearest_resistance: Optional[float] = None


@dataclass(frozen=True, slots=True)
class QuadOutput:
    """Section 9 — quad structure."""
    quads: list                = field(default_factory=list)
    current_quad: Optional[dict] = None


@dataclass(frozen=True, slots=True)
class OTEOutput:
    """Section 10 — optimal trade entry zones."""
    zones: list                = field(default_factory=list)
    in_zone: bool              = False
    current_zone: Optional[dict] = None


@dataclass(frozen=True, slots=True)
class TargetOutput:
    """Section 10.5 — objectives."""
    targets: list              = field(default_factory=list)
    primary_target: Optional[float] = None
    risk_reward_ratio: Optional[float] = None


@dataclass(frozen=True, slots=True)
class StopLossOutput:
    """Section 10.6 — protective stop."""
    price: Optional[float]     = None
    distance_pips: Optional[float] = None


# ═══════════════════════════════════════════════════════════════════
# 2. AGGREGATE — `Interpretation`
# ═══════════════════════════════════════════════════════════════════

@dataclass(frozen=True, slots=True)
class Interpretation:
    """Section 14 — one row per closed bar, all sections fused."""
    symbol: str
    tf: str
    as_of_unix: int

    fractal:     FractalOutput
    mss:         MSSOutput
    ma:          MAOutput
    fvg:         FVGOutput
    cons:        ConsolidationOutput
    liquidity:   LiquidityOutput
    profile:     ProfileOutput
    levels:      LevelsOutput
    quads:       QuadOutput
    ote:         OTEOutput
    targets:     TargetOutput
    stop:        StopLossOutput

    summary: str = ""


# ═══════════════════════════════════════════════════════════════════
# 3. FINAL OUTPUT — `Decision`
# ═══════════════════════════════════════════════════════════════════

@dataclass(frozen=True, slots=True)
class Decision:
    """Section 15 — unified conclusion + execution instructions."""
    symbol: str
    tf: str
    as_of_unix: int
    direction: str
    confidence: float
    entry_price: Optional[float]  = None
    target_price: Optional[float] = None
    stop_price: Optional[float]   = None
    reason: str                   = ""
    interpretation: Optional[Interpretation] = None

    def is_actionable(self, min_confidence: float = 0.6) -> bool:
        return (
            self.direction in ("BUY", "SELL")
            and self.confidence >= min_confidence
            and self.entry_price is not None
        )


# ═══════════════════════════════════════════════════════════════════
# 4. PROTOCOL — `SetupSink`
# ═══════════════════════════════════════════════════════════════════

class SetupSink(Protocol):
    def on_setup(self, decision: Decision) -> None: ...


# ═══════════════════════════════════════════════════════════════════
# 5. EXPORTS
# ═══════════════════════════════════════════════════════════════════

__all__ = [
    # section outputs
    "FractalOutput", "MSSOutput", "MAOutput", "FVGOutput",
    "ConsolidationOutput", "LiquidityOutput", "ProfileOutput",
    "LevelsOutput", "QuadOutput", "OTEOutput",
    "TargetOutput", "StopLossOutput",
    # aggregate + final
    "Interpretation", "Decision",
    # protocol
    "SetupSink",
]