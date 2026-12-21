# src/analysis/structures.py
"""
Event payloads — the wire contract.

Flat, self-contained: no imports from data_structures, no logic nouns.
Listeners import from here and never touch the engines' internals.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
from enum import Enum


class EventKind(str, Enum):
    FIRST_SWING_DETECTED     = "FirstSwingDetected"
    SWING_HIGH_CONFIRMED     = "SwingHighConfirmed"
    SWING_LOW_CONFIRMED      = "SwingLowConfirmed"
    COMPRESSED_SWING_FORMED  = "CompressedSwingFormed"
    COMPRESSED_SWING_RETIRED = "CompressedSwingRetired"
    CANDIDATE_LEG_STARTED    = "CandidateLegStarted"
    CANDIDATE_LEG_EXTENDED   = "CandidateLegExtended"
    EQUILIBRIUM_PROJECTION   = "EquilibriumProjectionUpdated"
    LEG_CONFIRMED            = "LegConfirmed"
    LEG_INVALIDATED          = "LegInvalidated"
    LEG_CLASSIFIED           = "LegClassified"
    MSS_DETECTED             = "MSSDetected"

    CONSOLIDATION_PAIR_CHECKED = "ConsolidationPairChecked"
    CONSOLIDATION_STARTED      = "ConsolidationStarted"
    CONSOLIDATION_FORMED       = "ConsolidationFormed"
    CONSOLIDATION_FAILED       = "ConsolidationFailed"
    CONSOLIDATION_EXITED       = "ConsolidationExited"


# ═══════════════════════════════════════════════════════════════════
# SWING PAYLOADS (Tier 1 + Tier 2)
# ═══════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class SwingDetectedPayload:
    index: int
    price: float
    swing_type: str
    compare: str
    reference_index: int | None
    between_index: int | None
    is_valid: bool
    unix_time: int


@dataclass(frozen=True)
class CompressedSwingPayload:
    index: int
    price: float
    swing_type: str
    compare: str
    reference_index: int | None
    collapsed_from: tuple[int, ...]
    unix_time: int


# ═══════════════════════════════════════════════════════════════════
# LEG PAYLOADS (Tier 3)
# ═══════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class CandidateLegStartedPayload:
    symbol: str
    tf: str
    direction: str
    start_price: float
    start_unix: int
    equilibrium: float
    started_at_unix: int


@dataclass(frozen=True)
class CandidateLegExtendedPayload:
    symbol: str
    tf: str
    direction: str
    start_price: float
    start_unix: int
    end_price: float
    end_unix: int
    equilibrium: float
    leg_size: float
    duration_bars: int
    # ── zone context (added) ────────────────────────────────
    current_price: float
    zone: str                  # discount | equilibrium | premium | beyond_b | beyond_a
    retracement_pct: float     # r ∈ [0,1] at current_price


@dataclass(frozen=True)
class EquilibriumProjectionPayload:
    symbol: str
    tf: str
    direction: str
    start_price: float
    end_price: float
    current_price: float
    leg_size: float
    old_equilibrium: float
    equilibrium: float
    retrace_direction: str
    distance_to_eq: float
    distance_pct: float
    leg_unix_start: int
    leg_unix_end: int
    # ── zone context (added) ────────────────────────────────
    zone: str


@dataclass(frozen=True)
class LegConfirmedPayload:
    symbol: str
    tf: str
    direction: str
    start_price: float
    end_price: float
    start_unix: int
    end_unix: int
    confirmed_at_price: float
    confirmed_at_unix: int
    equilibrium: float
    leg_size: float
    duration_bars: int
    confirmation_bars: int
    started_at_unix: int


@dataclass(frozen=True)
class LegInvalidatedPayload:
    symbol: str
    tf: str
    direction: str
    start_price: float
    end_price: float
    start_unix: int
    end_unix: int
    invalidated_at_price: float
    invalidated_at_unix: int
    reason: str


@dataclass(frozen=True)
class LegClassifiedPayload:
    """
    Emitted after a confirmed leg resolves — via A-break (reversal),
    B-break (continuation), or supersession by a newer confirmation.
    """
    symbol: str
    tf: str
    direction: str
    start_price: float          # A (origin)
    end_price: float            # B (extreme)
    start_unix: int
    end_unix: int
    confirmed_at_price: float
    confirmed_at_unix: int
    equilibrium: float

    outcome: str                # continuation | reversal | neither
    outcome_at_price: float
    outcome_at_unix: int
    outcome_reason: str         # b_broken_held | a_broken_held | superseded_by_new_confirmation
    new_extreme: bool
    bars_to_outcome: int
    final_zone: str             # zone at outcome time

@dataclass(frozen=True)
class MSSDetectedPayload:
    """
    One MSS observation — pending, confirmed, expired, or invalidated.

    status values:
        "pending"      the sweep happened — watching for a close past target
        "confirmed"    a close passed the target
        "expired"      7-day window passed without a break
        "invalidated"  replaced by a newer candidate (same direction)
    """
    symbol: str
    tf: str
    direction: str              # "bullish" | "bearish"
    structure_level: str        # "internal" (external later)
    status: str                 # "pending" | "confirmed" | "expired" | "invalidated"

    reference_price: float
    reference_index: int
    reference_unix: int

    trigger_price: float
    trigger_index: int
    trigger_unix: int

    target_price: float
    target_index: int
    target_unix: int

    created_unix: int
    detected_unix: int
    detected_index: int

    confirm_price: float | None
    confirm_index: int | None
    confirm_unix: int | None
    atr_at_break: float | None
    invalidated_reason: str | None


@dataclass(frozen=True)
class ConsolidationPayload:
    """
    One consolidation event — pair_checked, started, formed, failed, exited.

    Flat, self-contained: no imports from data_structures.
    Listeners import from here and never touch the logic internals.
    """
    # identity
    symbol: str
    tf: str
    kind: str                       # "pair_checked" | "started" | "formed" | "failed" | "exited"

    # pair identity
    pair_index: int
    pair_label: str

    # range box
    range_low: Optional[float] = None
    range_high: Optional[float] = None
    range_pips: Optional[float] = None

    # anchor
    anchor_index: Optional[int] = None
    anchor_unix: Optional[int] = None

    # pair_checked only
    check_result: Optional[str] = None    # "accepted" | "width_reject" | "invalid_range"
    reason: Optional[str] = None

    # lifecycle state
    state: Optional[str] = None            # candidate | confirmed | failed | exited
    start_index: Optional[int] = None
    start_unix: Optional[int] = None

    # counts
    candles_inside: int = 0
    wick_out_count: int = 0
    equilibrium_touches: int = 0
    candles_outside_run: int = 0
    outside_run_side: Optional[str] = None
    bars_since_start: int = 0

    # current location
    last_price: Optional[float] = None
    position: Optional[float] = None
    zone: Optional[str] = None

    # exit / failure
    exit_index: Optional[int] = None
    exit_unix: Optional[int] = None
    exit_price: Optional[float] = None
    exit_direction: Optional[str] = None
    fail_reason: Optional[str] = None







__all__ = [
    "EventKind",
    "SwingDetectedPayload", "CompressedSwingPayload",
    "CandidateLegStartedPayload", "CandidateLegExtendedPayload",
    "EquilibriumProjectionPayload", "LegConfirmedPayload", "ConsolidationPayload",
    "LegInvalidatedPayload", "LegClassifiedPayload",
    "MSSDetectedPayload",
]