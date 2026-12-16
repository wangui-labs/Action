# src/analysis/structures.py
"""
Event payloads — the wire contract.

Flat, self-contained: no imports from data_structures, no logic nouns.
Listeners import from here and never touch the engines' internals.
"""
from __future__ import annotations

from dataclasses import dataclass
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
    One MSS observation — either a candidate (confirmed=False) or a
    confirmed shift (confirmed=True).

    Both stages carry the same reference / trigger / break_level fields.
    The confirmed flag + break_* fields distinguish them.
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

    # detection time
    detected_unix: int
    detected_index: int

    # confirmed?
    confirmed: bool

    # break details — populated when confirmed=True, None otherwise
    break_price: float | None
    break_index: int | None
    break_unix: int | None
    break_distance_atr: float | None
    atr_at_break: float | None


__all__ = [
    "EventKind",
    "SwingDetectedPayload", "CompressedSwingPayload",
    "CandidateLegStartedPayload", "CandidateLegExtendedPayload",
    "EquilibriumProjectionPayload", "LegConfirmedPayload",
    "LegInvalidatedPayload", "LegClassifiedPayload",
    "MSSDetectedPayload",                            # ← ADD
]