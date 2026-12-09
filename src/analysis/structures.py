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